"""
Run PeSTo (Krapp et al., Nat. Commun. 2023, https://github.com/LBM-EPFL/PeSTo) on the LIGYSIS
test chains and store per-residue interface probabilities, so that they can be plugged into the
same pocket-level evaluation as seq2pocket (src/clustering/atom-pocket-level-evaluation-pesto.ipynb).

Output: {OUTPUT_DIR}/{pdb_id}{chain_id}.npy with shape (L, 5), where L is the number of residues
in the seq2pocket "mmCIF numbering" (CA atoms of the chain, author fields, model 1 - the same
indexing as cryptoshow_utils / data/coordinates/ligysis). Columns follow PeSTo's i_v4_1 output:
    0: protein, 1: DNA/RNA, 2: ion, 3: ligand, 4: lipid
Residues not seen by PeSTo get probability 0.

PeSTo is applied to the single protein chain only (ligands, waters, hydrogens and other chains are
removed), i.e. the same input as seq2pocket gets (one chain) and no ligand leakage.
"""
import argparse
import os
import sys

import numpy as np
import torch as pt
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from biotite.structure.io.pdbx import get_structure

PATH = '/home/skrhakv/Projects/seq2pocket'
PESTO_PATH = '/work/skrhakv/PeSTo'
PESTO_MODEL_PATH = f'{PESTO_PATH}/model/save/i_v4_1_2021-09-07_11-21'  # recommended model in the PeSTo README
CIF_FILES = f'{PATH}/data/cif_files'
COORDINATES_DIR = f'{PATH}/data/coordinates/ligysis'
LIGYSIS_ANNOTATION_PATH = f'{PATH}/data/data-extraction/ligysis_for_pocket_level_evaluation.csv'
OUTPUT_DIR = f'{PATH}/data/predictions/pesto'

sys.path.append(f'{PATH}/src/utils')
sys.path.insert(0, PESTO_MODEL_PATH)
sys.path.insert(0, PESTO_PATH)

import eval_utils
import cryptoshow_utils
from src.data_encoding import encode_structure, encode_features, extract_topology
from src.structure import clean_structure
from config import config_model
from model import Model


def collate_batch_features(batch_data, max_num_nn=64):
    # copied from PeSTo src/dataset.py (that module imports gemmi, which is not needed here)
    X = pt.cat([data[0] for data in batch_data], dim=0)
    q = pt.cat([data[2] for data in batch_data], dim=0)

    sizes = pt.tensor([data[3].shape for data in batch_data])

    ids_topk = pt.zeros((X.shape[0], max_num_nn), dtype=pt.long, device=X.device)
    M = pt.zeros(pt.Size(pt.sum(sizes, dim=0)), dtype=pt.float, device=X.device)
    for size, data in zip(pt.cumsum(sizes, dim=0), batch_data):
        ix1 = size[0]
        ix0 = ix1-data[3].shape[0]
        iy1 = size[1]
        iy0 = iy1-data[3].shape[1]
        ids_topk[ix0:ix1, :data[1].shape[1]] = data[1]+ix0+1
        M[ix0:ix1,iy0:iy1] = data[3]

    return X, ids_topk, q, M


def extract_topology_chunked(X, num_nn, chunk_size=4096):
    # memory-friendly equivalent of PeSTo's extract_topology (only ids_topk is needed);
    # used as a fallback for very large chains where the full N x N x 3 tensor does not fit
    knn = min(num_nn, X.shape[0])
    ids = []
    for start in range(0, X.shape[0], chunk_size):
        D = pt.cdist(X[start:start+chunk_size], X)
        D[D < 1e-2] = float('inf')
        ids.append(pt.topk(D, knn, dim=1, largest=False)[1])
    return pt.cat(ids, dim=0)


def load_atoms(pdb_id):
    """
    Load model 1 with author fields, plus a mask of polymer atoms. Non-polymer residues (ligands,
    including free amino acids such as GLY 901 in 1q7l) are listed in pdbx_nonpoly_scheme.
    """
    cif_file = pdbx.CIFFile.read(f'{CIF_FILES}/{pdb_id}.cif')
    atoms = get_structure(cif_file, model=1, use_author_fields=True)

    non_polymer_residues = set()
    if 'pdbx_nonpoly_scheme' in cif_file.block:
        scheme = cif_file.block['pdbx_nonpoly_scheme']
        for chain, residue_number, ins_code in zip(scheme['pdb_strand_id'].as_array(),
                                                   scheme['pdb_seq_num'].as_array(),
                                                   scheme['pdb_ins_code'].as_array()):
            non_polymer_residues.add((chain, int(residue_number), '' if ins_code in ('.', '?') else ins_code))

    is_polymer = np.array([(c, r, i) not in non_polymer_residues
                           for c, r, i in zip(atoms.chain_id, atoms.res_id.tolist(), atoms.ins_code)])
    return atoms, is_polymer


def load_chain(atoms, is_polymer, chain_id):
    """
    Load the protein chain as a PeSTo structure dictionary (same format as PeSTo's read_pdb).
    Returns the structure and the (auth residue number, insertion code) of every atom.
    """
    atoms = atoms[(atoms.chain_id == chain_id)
                  & is_polymer
                  & struc.filter_amino_acids(atoms)
                  & (atoms.element != 'H') & (atoms.element != 'D')]

    structure = {
        'xyz': atoms.coord.astype(np.float32),
        'name': np.array(atoms.atom_name),
        # PeSTo uses gemmi element names ('Se', not 'SE')
        'element': np.array([e.capitalize() for e in atoms.element]),
        'resname': np.array(atoms.res_name),
        'resid': np.array(atoms.res_id, dtype=np.int32),
        'het_flag': np.where(atoms.hetero, 'H', 'A'),
        'chain_name': np.array([f'{chain_id}:0'] * len(atoms)),
        'icode': np.array(atoms.ins_code),
    }
    residue_keys = list(zip(atoms.res_id.tolist(), atoms.ins_code.tolist()))
    return structure, residue_keys


def get_mmcif_residue_keys(atoms, is_polymer, chain_id):
    """
    The residue indexing used in the seq2pocket evaluation (see cryptoshow_utils.get_coordinates),
    restricted to polymer residues as in data/coordinates/ligysis. The non-polymer CA residues
    dropped here must come after the polymer ones, otherwise the indexing would be shifted.
    """
    ca_mask = (atoms.atom_name == 'CA') & (atoms.element == 'C') & (atoms.chain_id == chain_id)
    ca_is_polymer = is_polymer[ca_mask]
    number_of_polymer_residues = int(np.sum(ca_is_polymer))
    assert np.all(ca_is_polymer[:number_of_polymer_residues]), 'non-polymer CA residue inside the polymer chain'

    protein = atoms[ca_mask][:number_of_polymer_residues]
    keys = list(zip(protein.res_id.tolist(), protein.ins_code.tolist()))
    sequence = ''.join(cryptoshow_utils.three_to_one(r) for r in protein.res_name)
    return keys, sequence


@pt.no_grad()
def predict(model, structure, device):
    # same steps as PeSTo apply_model.ipynb
    structure = clean_structure(structure)

    X, M = encode_structure(structure)
    q = encode_features(structure)[0]
    try:
        ids_topk, _, _, _, _ = extract_topology(X.to(device), 64)
    except pt.cuda.OutOfMemoryError:
        pt.cuda.empty_cache()
        ids_topk = extract_topology_chunked(X.to(device), 64)
    ids_topk = ids_topk.cpu()

    X, ids_topk, q, M = collate_batch_features([[X, ids_topk, q, M]])
    z = model(X.to(device), ids_topk.to(device), q.to(device), M.float().to(device))
    return pt.sigmoid(z).cpu().numpy()  # (number of residues, 5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', default=OUTPUT_DIR)
    parser.add_argument('--limit', type=int, default=None, help='process only the first N chains (for testing)')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = pt.device('cuda' if pt.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model = Model(config_model)
    model.load_state_dict(pt.load(f'{PESTO_MODEL_PATH}/model_ckpt.pt', map_location=pt.device('cpu')))
    model = model.eval().to(device)

    _, sequences = eval_utils.read_test_binding_residues(data_path=LIGYSIS_ANNOTATION_PATH, pocket_types=['NON_CRYPTIC'])
    protein_ids = list(sequences.keys())[:args.limit]

    failed = []
    for i, protein_id in enumerate(protein_ids):
        pdb_id, chain_id = protein_id.split('_')
        output_path = f'{args.output_dir}/{pdb_id}{chain_id}.npy'
        if os.path.exists(output_path) and not args.overwrite:
            continue
        print(f'Processing {protein_id} ({i+1}/{len(protein_ids)})...', flush=True)

        try:
            atoms, is_polymer = load_atoms(pdb_id)
            structure, atom_residue_keys = load_chain(atoms, is_polymer, chain_id)
            p = predict(model, structure, device)

            # clean_structure renumbers residues 1..n in order of appearance, so the i-th row of p
            # belongs to the i-th distinct (res_id, ins_code) along the atom list
            pesto_residue_keys = list(dict.fromkeys(atom_residue_keys))
            assert len(pesto_residue_keys) == p.shape[0], f'{len(pesto_residue_keys)} residues vs {p.shape[0]} predictions'
            pesto_scores = dict(zip(pesto_residue_keys, p))

            mmcif_keys, sequence = get_mmcif_residue_keys(atoms, is_polymer, chain_id)
            probabilities = np.zeros((len(mmcif_keys), p.shape[1]), dtype=np.float32)
            missing = 0
            for j, key in enumerate(mmcif_keys):
                if key in pesto_scores:
                    probabilities[j] = pesto_scores[key]
                else:
                    missing += 1

            coordinates = np.load(f'{COORDINATES_DIR}/{pdb_id}{chain_id}.npy')
            assert coordinates.shape[0] == probabilities.shape[0], f'{coordinates.shape[0]} coordinates vs {probabilities.shape[0]} residues'
            if missing > 0:
                print(f'  WARNING: {missing} residues without PeSTo prediction (set to 0)')
            if sequence != sequences[protein_id]:
                print(f'  WARNING: structure sequence differs from annotation sequence')

            np.save(output_path, probabilities)
        except Exception as e:
            print(f'  ERROR: {protein_id}: {e}')
            failed.append(protein_id)

    print(f'Done. Failed: {len(failed)} {failed}')
    if len(failed) > 0:
        # do not start the (long) evaluation with missing predictions
        sys.exit(1)


if __name__ == '__main__':
    main()
