#!/usr/bin/env python3
"""Seq2Pocket inference: a structure -> ranked 3D binding pockets (JSON).

    python run_seq2pocket.py proteins.txt --task gbs --size 3B -o out.json
"""
import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn


# Version of the output JSON schema (semver pre-release; still unstable).
FORMAT_VERSION = '0.1.0-beta'

# HF repo holding the model / smoother files
MODELS_REPO = os.environ.get('SEQ2POCKET_MODELS_REPO', 'skrhakv/seq2pocket')

# (task, size) -> model file, size-matched smoother, ESM2 backbone.
MODEL_CATALOGUE = {
    ('gbs', '3B'):   {'model': 'gbs-model.pt',      'smoother': 'smoother.pt',
                      'backbone': 'facebook/esm2_t36_3B_UR50D'},
    ('gbs', '650M'): {'model': 'gbs-model-650M.pt', 'smoother': 'smoother-650M.pt',
                      'backbone': 'facebook/esm2_t33_650M_UR50D'},
    ('cbs', '3B'):   {'model': 'cbs-model.pt',      'smoother': 'smoother.pt',
                      'backbone': 'facebook/esm2_t36_3B_UR50D'},
    ('cbs', '650M'): {'model': 'cbs-model-650M.pt', 'smoother': 'smoother-650M.pt',
                      'backbone': 'facebook/esm2_t33_650M_UR50D'},
}

MAX_LENGTH                   = 1024
SEQUENCE_MAX_LENGTH          = MAX_LENGTH - 2      # room for [CLS]/[SEP]
DECISION_THRESHOLD           = 0.7                 # GBS/CBS positive cutoff
SMOOTHING_DECISION_THRESHOLD = 0.4                 # smoother positive cutoff
POSITIVE_DIST_THR            = 15                  # smoother neighbourhood (Å)
CLUSTER_BANDWIDTH            = 9.0                 # MeanShift bandwidth (Å)
SMOOTHER_SEED                = 32                  # torch seed for smoother dropout (publication)
POINTS_DENSITY_PER_ATOM      = 50                  # SASA points per atom
PROBE_RADIUS                 = 1.6                 # SASA probe radius (Å)


class CryptoBenchClassifier(nn.Module):
    """Smoothing classifier. Layer dims come from the loaded weights, so one
    definition serves both sizes (650M input 1280*2, 3B input 2560*2)."""
    def __init__(self, dim=2048, dropout=0.5, input_dim=2560 * 2):
        super().__init__()
        self.layer_1  = nn.Linear(input_dim, dim)
        self.dropout1 = nn.Dropout(dropout)
        self.layer_2  = nn.Linear(dim, dim)
        self.dropout2 = nn.Dropout(dropout)
        self.layer_3  = nn.Linear(dim, 1)
        self.relu     = nn.ReLU()

    def forward(self, x):
        return self.layer_3(self.dropout2(self.relu(
            self.layer_2(self.dropout1(self.relu(self.layer_1(x)))))))


def _register_unpickle_classes():
    """Register the classes the pickled models reference: FinetunedEsmModel
    (from tutorial/finetuning_utils.py) and CryptoBenchClassifier (under __main__)."""
    import __main__
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'tutorial'))
    from finetuning_utils import FinetunedEsmModel, FinetuneESM, MultitaskFinetunedEsmModel
    setattr(__main__, 'FinetunedEsmModel', FinetunedEsmModel)
    setattr(__main__, 'FinetuneESM', FinetuneESM)
    setattr(__main__, 'MultitaskFinetunedEsmModel', MultitaskFinetunedEsmModel)
    setattr(__main__, 'CryptoBenchClassifier', CryptoBenchClassifier)


_AA3 = {
    'Aba': 'A', 'Ace': 'X', 'Acr': 'X', 'Ala': 'A', 'Aly': 'K', 'Arg': 'R',
    'Asn': 'N', 'Asp': 'D', 'Cas': 'C', 'Ccs': 'C', 'Cme': 'C', 'Csd': 'C',
    'Cso': 'C', 'Csx': 'C', 'Cys': 'C', 'Dal': 'A', 'Dbb': 'T', 'Dbu': 'T',
    'Dha': 'S', 'Gln': 'Q', 'Glu': 'E', 'Gly': 'G', 'Glz': 'G', 'His': 'H',
    'Hse': 'S', 'Ile': 'I', 'Leu': 'L', 'Llp': 'K', 'Lys': 'K', 'Men': 'N',
    'Met': 'M', 'Mly': 'K', 'Mse': 'M', 'Nh2': 'X', 'Nle': 'L', 'Ocs': 'C',
    'Pca': 'E', 'Phe': 'F', 'Pro': 'P', 'Ptr': 'Y', 'Sep': 'S', 'Ser': 'S',
    'Thr': 'T', 'Tih': 'A', 'Tpo': 'T', 'Trp': 'W', 'Tyr': 'Y', 'Unk': 'X',
    'Val': 'V', 'Ycm': 'C', 'Sec': 'U', 'Pyl': 'O', 'Mhs': 'H', 'Snm': 'S',
    'Mis': 'S', 'Seb': 'S', 'Hic': 'H', 'Fme': 'M', 'Asb': 'D', 'Sah': 'C',
    'Smc': 'C', 'Tpq': 'Y', 'Onl': 'X', 'Tox': 'W', '5x8': 'X', 'Ddz': 'A',
}


def _three_to_one(code: str) -> str:
    return _AA3.get(code[0].upper() + code[1:].lower(), 'X')


class _LenientMMCIFParser:
    """Bio.PDB's MMCIFParser aborts the whole structure if any atom has a
    non-numeric B factor (e.g. '?' in SWISS-MODEL/ModelArchive
    files with no experimental B factors) -> swap bad values for '0.00'
    before Biopython builds the structure.
    """

    def __init__(self, QUIET=True):
        self.QUIET = QUIET

    def get_structure(self, structure_id, filename):
        from Bio.PDB import MMCIFParser
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        parser = MMCIFParser(QUIET=self.QUIET)
        parser._mmcif_dict = MMCIF2Dict(filename)
        bfactors = parser._mmcif_dict.get('_atom_site.B_iso_or_equiv')
        if bfactors:
            for i, value in enumerate(bfactors):
                try:
                    float(value)
                except ValueError:
                    bfactors[i] = '0.00'
        parser._build_structure(structure_id)
        parser._structure_builder.set_header(parser._get_header())
        return parser._structure_builder.get_structure()


def _get_parser(path: Path):
    from Bio.PDB import PDBParser
    if path.suffix.lower() in ('.cif', '.mmcif'):
        return _LenientMMCIFParser(QUIET=True)
    return PDBParser(QUIET=True)


def parse_chain(pdb_path: Path, chain_id: str):
    """Return (auth_res_ids, icodes, sequence, CA_coords) for the requested chain."""
    model = _get_parser(pdb_path).get_structure('prot', str(pdb_path))[0]
    if chain_id not in model:
        available = ', '.join(c.id for c in model.get_chains())
        raise ValueError(f"chain '{chain_id}' not found (available: {available})")

    # Every residue with a carbon CA atom, HETATM ones (e.g. MSE) included -- the
    # same residue list as the training/evaluation data (biotite CA atoms, element C).
    res_ids, icodes, seq, coords = [], [], [], []
    for residue in model[chain_id].get_residues():
        _, seqnum, icode = residue.get_id()
        if 'CA' not in residue or residue['CA'].element != 'C':
            continue
        res_ids.append(seqnum)
        icodes.append(icode.strip())
        seq.append(_three_to_one(residue.get_resname()))
        coords.append(residue['CA'].get_vector().get_array())
    return res_ids, icodes, ''.join(seq), np.array(coords, dtype=np.float32)


def _as_list(v):
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def parse_structure_meta(pdb_path: Path):
    """Return (pdb_model_number, label_map) for the first model of the structure.

    label_map maps a Biopython auth residue key
    (auth_chain, auth_seqnum, icode) -> [label_chain, label_seqnum]; it is empty
    for PDB inputs, where the label scheme equals the auth scheme."""
    if pdb_path.suffix.lower() not in ('.cif', '.mmcif'):
        model = _get_parser(pdb_path).get_structure('prot', str(pdb_path))[0]
        return (getattr(model, 'serial_num', None) or 1, {})

    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    d = MMCIF2Dict(str(pdb_path))
    auth_chain = _as_list(d.get('_atom_site.auth_asym_id'))
    auth_seq   = _as_list(d.get('_atom_site.auth_seq_id'))
    icodes     = _as_list(d.get('_atom_site.pdbx_PDB_ins_code'))
    lab_chain  = _as_list(d.get('_atom_site.label_asym_id'))
    lab_seq    = _as_list(d.get('_atom_site.label_seq_id'))
    models     = _as_list(d.get('_atom_site.pdbx_PDB_model_num'))

    first = models[0] if models else None
    pdb_model_number = int(first) if first not in (None, '', '.', '?') else 1

    def _norm_ic(v):
        v = (v or '').strip()
        return '' if v in ('?', '.') else v

    label_map = {}
    for i in range(len(auth_chain)):
        if models and models[i] != first:            # first model only
            continue
        try:
            key = (auth_chain[i], int(auth_seq[i]), _norm_ic(icodes[i] if icodes else ''))
        except (ValueError, IndexError):
            continue
        ls = lab_seq[i] if i < len(lab_seq) else None
        label_seq = None if ls in (None, '.', '?', '') else int(ls)
        label_map[key] = [lab_chain[i] if i < len(lab_chain) else None, label_seq]
    return pdb_model_number, label_map


def compute_distance_matrix(coords: np.ndarray) -> np.ndarray:
    coords = np.array(coords)
    return np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)


def compute_prediction(sequence, model, tokenizer, device) -> np.ndarray:
    """Per-residue GBS/CBS probabilities, chunked for sequences > 1022."""
    out_all = []
    for i in range(0, len(sequence), SEQUENCE_MAX_LENGTH):
        chunk = sequence[i: i + SEQUENCE_MAX_LENGTH]
        enc = tokenizer(chunk, max_length=MAX_LENGTH, padding='max_length',
                        truncation=True, return_tensors='pt')
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(enc)
        if isinstance(out, tuple):                  # CBS model returns a tuple
            out = out[0]
        out = out.squeeze(0)[enc['attention_mask'].squeeze(0).bool()][1:-1]
        out_all.extend(torch.sigmoid(out).detach().cpu().float().numpy())
    return np.array(out_all).flatten()


def generate_embedding(sequence, esm_model, tokenizer, device) -> np.ndarray:
    """Per-residue standalone ESM2 embeddings for the smoother (same chunking)."""
    chunks = []
    for i in range(0, len(sequence), SEQUENCE_MAX_LENGTH):
        enc = tokenizer(sequence[i: i + SEQUENCE_MAX_LENGTH], return_tensors='pt')
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = esm_model(**enc)
        chunks.append(out.last_hidden_state[0, 1:-1].detach().cpu().float().numpy())
    return np.concatenate(chunks, axis=0)


def smooth_predictions(probabilities, embedding, distance_matrix, smoother, device):
    """Promote label-0 residues near a pocket if the smoother agrees."""
    predictions = (probabilities > DECISION_THRESHOLD).astype(float)
    for residue_idx in np.where(predictions == 0.0)[0]:
        close_idx = np.where(distance_matrix[residue_idx] < POSITIVE_DIST_THR)[0]
        close_binding = np.intersect1d(close_idx, np.where(predictions == 1.0)[0])
        if len(close_binding) == 0:
            continue
        elif len(close_binding) == 1:
            surrounding = embedding[close_binding].reshape(-1)
        else:
            surrounding = np.mean(embedding[close_binding], axis=0).reshape(-1)

        concat = torch.tensor(
            np.concatenate([embedding[residue_idx], surrounding]),
            dtype=torch.float32).to(device)
        if torch.sigmoid(smoother(concat).squeeze()) > SMOOTHING_DECISION_THRESHOLD:
            predictions[residue_idx] = 1.0
    return predictions


# SASA surface MeanShift clustering — self-contained port of get_protein_surface_points
# + cluster_atoms_by_surface (src/utils/clustering_utils.py), generalised to several
# chains: SAS points are computed on all selected chains together and residues are
# keyed by (chain, seqnum, icode), so one pocket may span more than one chain.
def _surface_points_for_chains(model, chain_ids, predicted_binding_sites: set):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import Bio.PDB.SASA
    import SASA as _custom_sasa
    Bio.PDB.SASA.ShrakeRupley = _custom_sasa.ShrakeRupley   # sets atom.sasa_points

    # Keep only the selected chains and their residues with a carbon CA atom, in
    # place (model is a throwaway re-parse) -- the residues parse_chain() predicts,
    # so modified residues such as MSE can end up in a pocket.
    for chain in list(model):
        if chain.id not in chain_ids:
            model.detach_child(chain.id)
            continue
        for residue in list(chain):
            if 'CA' not in residue or residue['CA'].element != 'C':
                chain.detach_child(residue.get_id())
    _custom_sasa.ShrakeRupley(n_points=POINTS_DENSITY_PER_ATOM,
                              probe_radius=PROBE_RADIUS).compute(model, level='A')

    # Atoms get a running index: serial numbers are not guaranteed unique across chains.
    surface_points, map_point_to_atom = [], []
    map_atom_to_residue, atom_coords = {}, {}
    for residue in model.get_residues():
        _, seqnum, icode = residue.get_id()
        key = (residue.get_parent().id, seqnum, icode.strip())
        if key not in predicted_binding_sites:
            continue
        representative = residue['CA'] if 'CA' in residue else next(residue.get_atoms())
        n_points = 0
        for atom in residue.get_atoms():
            atom_id = len(atom_coords)
            n_points += len(atom.sasa_points)
            surface_points.append(atom.sasa_points)
            map_point_to_atom.extend([atom_id] * len(atom.sasa_points))
            map_atom_to_residue[atom_id] = key
            atom_coords[atom_id] = atom.get_vector().get_array()
        if n_points == 0:                           # fully buried: fall back to CA
            rep_id = len(atom_coords)
            rep_coord = representative.get_vector().get_array()
            surface_points.append(rep_coord.reshape(1, -1))
            map_point_to_atom.append(rep_id)
            map_atom_to_residue[rep_id] = key
            atom_coords[rep_id] = rep_coord

    if not surface_points:
        return np.empty((0, 3)), np.array([]), {}, {}
    return (np.vstack(surface_points), np.array(map_point_to_atom),
            map_atom_to_residue, atom_coords)


def cluster_binding_residues_sasa(pdb_path, chain_ids, probs_by_key,
                                  eps=CLUSTER_BANDWIDTH):
    """Cluster the predicted residues of all `chain_ids` together.

    probs_by_key maps (chain, seqnum, icode) of every predicted binding residue to
    its probability. Returns one dict per MeanShift cluster, indexed by cluster label:
    {'residues': [key, ...],
     'atom_score': sum of squared residue probabilities over the cluster's atoms
                   (scoring of src/utils/clustering_utils.py, used in the publication),
     'atom_center': mean coordinate of the atoms voting for this cluster}.
    A cluster can end up with no residues if all of them voted for other clusters.
    Returns None if none of the predicted residues has an atom."""
    from sklearn.cluster import MeanShift
    from collections import Counter

    model = _get_parser(pdb_path).get_structure('prot', str(pdb_path))[0]
    all_points, map_point_to_atom, map_atom_to_residue, atom_coords = \
        _surface_points_for_chains(model, set(chain_ids), set(probs_by_key))
    if all_points.shape[0] == 0:
        return None

    point_labels = MeanShift(bandwidth=eps, bin_seeding=True, n_jobs=-1) \
        .fit(all_points).labels_

    atom_labels = {}                                # majority-vote each atom
    for atom_id in np.unique(map_point_to_atom):
        idx = np.where(map_point_to_atom == atom_id)[0]
        atom_labels[atom_id] = Counter(point_labels[idx]).most_common(1)[0][0]

    residue_votes = defaultdict(lambda: defaultdict(int))
    cluster_atoms = defaultdict(list)
    atom_scores = defaultdict(float)
    for atom_id, label in atom_labels.items():
        residue_votes[map_atom_to_residue[atom_id]][label] += 1
        cluster_atoms[label].append(atom_coords[atom_id])
        atom_scores[label] += probs_by_key[map_atom_to_residue[atom_id]] ** 2

    cluster_residues = defaultdict(list)
    for key, votes in residue_votes.items():
        cluster_residues[max(votes, key=votes.get)].append(key)

    return [{'residues':    cluster_residues.get(label, []),
             'atom_score':  atom_scores[label],
             'atom_center': np.mean(cluster_atoms[label], axis=0)}
            for label in range(max(atom_labels.values()) + 1)]


def get_model_path(filename, models_dir: Path) -> Path:
    """Local file in models_dir if present, else download just this file from HF."""
    local = models_dir / filename
    if local.exists():
        return local
    from huggingface_hub import hf_hub_download
    print(f'Fetching {filename} from HF ({MODELS_REPO}) ...', flush=True)
    return Path(hf_hub_download(repo_id=MODELS_REPO, filename=filename))


def _to_device(module, device):
    module.to(device)
    if device == 'cpu':
        module.float()      # models saved as fp16; most CPU ops need fp32
    return module.eval()


def load_models(task, size, models_dir: Path, device, use_smoother: bool):
    from transformers import AutoTokenizer, EsmModel

    spec = MODEL_CATALOGUE[(task, size)]
    backbone = spec['backbone']

    print(f'Loading tokenizer ({backbone}) ...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(backbone)

    print(f'Loading {task.upper()} {size} model: {spec["model"]} ...', flush=True)
    gbs_model = _to_device(
        torch.load(get_model_path(spec['model'], models_dir),
                   weights_only=False, map_location='cpu'), device)

    esm_standalone = smoother = None
    if use_smoother:
        print('Loading standalone ESM2 backbone for smoother embeddings ...', flush=True)
        esm_standalone = _to_device(EsmModel.from_pretrained(backbone), device)
        print(f'Loading smoother: {spec["smoother"]} ...', flush=True)
        smoother = _to_device(
            torch.load(get_model_path(spec['smoother'], models_dir),
                       weights_only=False, map_location='cpu'), device)
        # Dropout stays active at inference, as in the published evaluation
        # (the smoother was saved and evaluated in training mode); see SMOOTHER_SEED.
        smoother.train()

    return tokenizer, gbs_model, esm_standalone, smoother


def predict_chain(pdb_path, chain_id, tokenizer, gbs_model, esm_standalone,
                  smoother, device, use_smoother) -> dict:
    """Residue-level prediction (+ smoothing) for one chain. Smoothing only looks
    at residues of the same chain, as the smoother was trained on single chains."""
    res_ids, icodes, sequence, coords = parse_chain(pdb_path, chain_id)

    probs = compute_prediction(sequence, gbs_model, tokenizer, device)
    if use_smoother:
        embedding = generate_embedding(sequence, esm_standalone, tokenizer, device)
        preds = smooth_predictions(probs, embedding, compute_distance_matrix(coords),
                                   smoother, device)
    else:
        preds = (probs > DECISION_THRESHOLD).astype(float)

    return {'chain_id': chain_id, 'res_ids': res_ids, 'icodes': icodes,
            'coords': coords, 'probabilities': probs, 'predictions': preds}


def cluster_chain_predictions(pdb_path, chain_predictions):
    """Cluster the binding residues of all predicted chains together.

    chain_predictions is a list of predict_chain() outputs. Returns the clusters of
    cluster_binding_residues_sasa() sorted by atom_score (best first, as in the
    publication), [] if no residue is predicted as binding, or None if the
    clustering has no atoms to work with."""
    probs_by_key = {}
    for pred in chain_predictions:
        for i in np.where(pred['predictions'] == 1.0)[0]:
            key = (pred['chain_id'], pred['res_ids'][i], pred['icodes'][i])
            probs_by_key[key] = float(pred['probabilities'][i])
    if not probs_by_key:
        return []

    clusters = cluster_binding_residues_sasa(
        pdb_path, [pred['chain_id'] for pred in chain_predictions], probs_by_key)
    if clusters is None:
        return None
    return sorted(clusters, key=lambda c: c['atom_score'], reverse=True)


def predict_structure(pdb_path, chain_ids, label_map, tokenizer, gbs_model,
                      esm_standalone, smoother, device, use_smoother,
                      log_prefix='') -> dict:
    """Run the pipeline on the given chains of one structure -> {ranked_pockets: [...]}.

    Every chain is predicted (and smoothed) separately, then the binding residues of
    all chains are clustered together, so a pocket may span several chains."""
    chain_predictions = []
    for chain_id in chain_ids:
        try:
            chain_predictions.append(predict_chain(
                pdb_path, chain_id, tokenizer, gbs_model, esm_standalone,
                smoother, device, use_smoother))
        except Exception as e:
            print(f'{log_prefix}WARN {pdb_path.name} [{chain_id}]: {e}', flush=True)

    # Per residue identity (auth/label tuples), CA coord and probability.
    res_info = {}
    for pred in chain_predictions:
        chain_id = pred['chain_id']
        for seqnum, icode, ca, prob in zip(pred['res_ids'], pred['icodes'],
                                           pred['coords'], pred['probabilities']):
            lab = label_map.get((chain_id, seqnum, icode)) if label_map else None
            label_chain, label_seq = lab if lab else (chain_id, seqnum)
            res_info[(chain_id, seqnum, icode)] = {
                'auth':  [chain_id, seqnum, icode],
                'label': [label_chain, label_seq, icode],
                'ca':    ca,
                'prob':  float(prob),
            }

    try:
        clusters = cluster_chain_predictions(pdb_path, chain_predictions)
    except Exception as e:
        print(f'{log_prefix}WARN clustering {pdb_path.name}: {e}', flush=True)
        clusters = None
    if clusters is None:                            # fallback: one pocket
        binding = [(pred['chain_id'], pred['res_ids'][i], pred['icodes'][i])
                   for pred in chain_predictions
                   for i in np.where(pred['predictions'] == 1.0)[0]]
        pockets = [binding] if binding else []
    else:
        pockets = [c['residues'] for c in clusters if c['residues']]

    order = {key: i for i, key in enumerate(res_info)}   # chain order, then sequence order
    ranked_pockets = []
    for rank, keys in enumerate(pockets, 1):
        pocket_res = sorted((k for k in keys if k in res_info), key=order.get)
        center = np.array([res_info[k]['ca'] for k in pocket_res]).mean(axis=0)
        ranked_pockets.append({
            'rank': rank,
            'auth_residues':  [res_info[k]['auth']  for k in pocket_res],
            'label_residues': [res_info[k]['label'] for k in pocket_res],
            'probability': float(np.mean([res_info[k]['prob'] for k in pocket_res])),
            'center': {'x': float(center[0]), 'y': float(center[1]),
                       'z': float(center[2])},
        })

    return {'ranked_pockets': ranked_pockets}


def read_batch(batch_file) -> list:
    """Parse the batch manifest into structure paths (one path per line).

    '#' comments and blank lines are ignored. A single protein is just a
    one-line file. Every protein chain in each structure is predicted, and the
    predicted residues of all chains are clustered together.
    """
    paths = []
    for line in Path(batch_file).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith('#'):
            paths.append(Path(line))
    return paths


def list_protein_chains(pdb_path) -> list:
    """Chain IDs that contain at least one standard residue with a CA atom."""
    model = _get_parser(pdb_path).get_structure('prot', str(pdb_path))[0]
    return [chain.id for chain in model
            if any(not r.get_id()[0].strip() and 'CA' in r for r in chain)]


def run(args) -> dict:
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        print('WARNING: --device cuda but no GPU visible; using CPU.', flush=True)
        device = 'cpu'
    print(f'Device: {device}', flush=True)

    inputs = read_batch(args.batch)
    if not inputs:
        raise SystemExit(f'Batch file {args.batch} lists no structures.')

    use_smoother = not args.no_smooth
    spec = MODEL_CATALOGUE[(args.task, args.size)]

    _register_unpickle_classes()
    tokenizer, gbs_model, esm_standalone, smoother = load_models(
        args.task, args.size, Path(args.models_dir), device, use_smoother)

    # Tool-specific run parameters (grouped so the general fields stay predictor-agnostic).
    parameters = {
        'task': args.task, 'model_size': args.size, 'model_file': spec['model'],
        'smoothing': use_smoother, 'device': device,
        'decision_threshold': DECISION_THRESHOLD,
        'cluster_bandwidth': CLUSTER_BANDWIDTH,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, pdb_path in enumerate(inputs, 1):
        try:
            pdb_model_number, label_map = parse_structure_meta(pdb_path)
            chains = list_protein_chains(pdb_path)
        except Exception as e:
            print(f'[{i}/{len(inputs)}] WARN {pdb_path.name}: {e}', flush=True)
            continue

        # Re-seed per structure: smoother dropout is random, so this makes each
        # structure's prediction reproducible and independent of the batch order.
        torch.manual_seed(SMOOTHER_SEED)
        try:
            pred = predict_structure(pdb_path, chains, label_map, tokenizer,
                                     gbs_model, esm_standalone, smoother,
                                     device, use_smoother,
                                     log_prefix=f'[{i}/{len(inputs)}] ')
        except Exception as e:
            print(f'[{i}/{len(inputs)}] WARN {pdb_path.name}: {e}', flush=True)
            continue
        print(f'[{i}/{len(inputs)}] {pdb_path.stem} [{",".join(chains)}]: '
              f'{len(pred["ranked_pockets"])} pocket(s).', flush=True)
        predictions = [pred]

        result = {
            'format': FORMAT_VERSION,
            'metadata': {
                'tool': 'seq2pocket',
                'structure_id': pdb_path.stem,
                'input_file': str(pdb_path),
                'pdb_model_number': pdb_model_number,
                'parameters': parameters,
            },
            'predictions': predictions,
        }
        out_path = out_dir / f'{pdb_path.stem}.json'
        out_path.write_text(json.dumps(result, indent=2))
        print(f'[{i}/{len(inputs)}] Wrote {out_path}', flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='Seq2Pocket: predict 3D ligand binding pockets for a batch of structures.')
    p.add_argument('batch',
                   help='Batch manifest: one structure path per line '
                        '(a single protein = a one-line file).')
    p.add_argument('--task', choices=['gbs', 'cbs'], default='gbs',
                   help='General (gbs) or cryptic (cbs) binding sites.')
    p.add_argument('--size', choices=['650M', '3B'], default='3B',
                   help='ESM2 backbone size.')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--no-smooth', action='store_true',
                   help='Skip the embedding-supported smoothing step.')
    p.add_argument('--models-dir', default='/models',
                   help='Directory holding the model .pt files.')
    p.add_argument('-o', '--out-dir', default='.',
                   help='Output directory for the per-structure JSON files '
                        '(one <structure_id>.json each). Default: current dir.')
    return p.parse_args(argv)


def main():
    run(parse_args())


if __name__ == '__main__':
    main()
