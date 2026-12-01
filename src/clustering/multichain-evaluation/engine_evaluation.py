"""Evaluate the multi-chain engine (run_seq2pocket.py) on the CryptoBench test set.

The engine predicts every chain, then clusters the binding residues of all chains together, so a pocket
may span several chains. Only the evaluated chains are predicted: the annotated chain for the
single-chain entries, the union of the `apo_chain` chains for the multi-chain entries.

Metrics follow ../atom-pocket-level-evaluation-cryptobench.ipynb and are reported for the single-chain
entries (the subset of the publication), the multi-chain entries and both (the whole test set).
Per-chain predictions are cached in data/predictions/cbs-model-multichain-clustering/engine/.
"""
import os
import sys
import json
import pickle
from pathlib import Path

import numpy as np
import torch

PATH = '/home/skrhakv/Projects/seq2pocket'
sys.path.insert(0, PATH)
sys.path.append(f'{PATH}/src/utils')
import run_seq2pocket as engine
import eval_utils
import clustering_utils
from extraction_utils import get_binding_site_clusters
import biotite.structure.io.pdbx as pdbx
from biotite.structure.io.pdbx import get_structure

CIF_FILES = f'{PATH}/data/cif_files'
MODELS_DIR = f'{PATH}/data/models'
COORDINATES_DIR = f'{PATH}/data/coordinates/cryptobench'
CB_PATH = f'{PATH}/data/data-extraction/cryptobench-clustered-binding-sites-without-ligysis.csv'
CB_TEST_PATH = f'{PATH}/data/data-extraction/cryptobench-dataset/folds/test.json'
OUTPUT_DIR = f'{PATH}/data/predictions/cbs-model-multichain-clustering'
CACHE_DIR = f'{OUTPUT_DIR}/engine'
DCC_HIT_THRESHOLD = 12.0  # Angstrom, Javier et al. Table 4 correctness gate for RRO
K = 2
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def cif_path(pdb_id):
    return Path(f'{CIF_FILES}/{pdb_id}.cif')


def ca_coordinates(pdb_id, chain_ids):
    """{(chain, auth seqnum, icode): CA coordinate}, in chain order (biotite, as the ground truth)."""
    protein = get_structure(pdbx.CIFFile.read(str(cif_path(pdb_id))), model=1, use_author_fields=True)
    protein = protein[(protein.atom_name == 'CA') & (protein.element == 'C')]
    coords = {}
    for chain_id in chain_ids:
        chain = protein[protein.chain_id == chain_id]
        for res_id, icode, coord in zip(chain.res_id, chain.ins_code, chain.coord):
            coords[(chain_id, int(res_id), str(icode).strip())] = coord
    return coords


def merge_binding_sites(entries):
    """Merge overlapping binding sites of one apo structure (same procedure as extract-cryptobench.ipynb)."""
    binding_sites = [entry['apo_pocket_selection'] for entry in entries]
    clusters = get_binding_site_clusters(binding_sites).reshape(-1) if len(binding_sites) > 1 else [0]
    merged = []
    for cluster_id in range(max(clusters) + 1):
        residues = set()
        for binding_site, cluster in zip(binding_sites, clusters):
            if cluster == cluster_id:
                residues.update(binding_site)
        merged.append(sorted((chain_id, int(seqnum), '') for chain_id, seqnum in (r.split('_') for r in residues)))
    return merged


def build_entries():
    """(pdb_id, chain_ids, actual_binding_sites) for the single-chain and the multi-chain entries."""
    binding_residues, sequences = eval_utils.read_test_binding_residues(CB_PATH)
    single = []
    for protein_id in sequences:
        pdb_id, chain_id = protein_id.split('_')
        chain_ca = ca_coordinates(pdb_id, [chain_id])
        chain_keys = list(chain_ca)
        assert np.allclose(np.load(f'{COORDINATES_DIR}/{pdb_id}{chain_id}.npy'), np.array(list(chain_ca.values())))
        single.append((pdb_id, [chain_id], [[chain_keys[int(residue.split('_')[1])] for residue in pocket]
                                            for pocket in binding_residues[protein_id]]))

    with open(CB_TEST_PATH) as f:
        cryptobench_test = json.load(f)
    single_ids = {pdb_id for pdb_id, _, _ in single}
    multi = []
    for pdb_id, entries in cryptobench_test.items():
        if all('-' not in entry['apo_chain'] for entry in entries):
            continue
        assert pdb_id not in single_ids
        chain_ids = sorted({chain_id for entry in entries for chain_id in entry['apo_chain'].split('-')})
        multi.append((pdb_id, chain_ids, merge_binding_sites(entries)))
    assert len(single) + len(multi) == len(cryptobench_test)
    return single, multi


def predict_entry(pdb_id, chain_ids, models):
    """engine.predict_chain() for the evaluated chains of one structure, seeded as in engine.run()."""
    cache_path = f'{CACHE_DIR}/{pdb_id}.pkl'
    if os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    torch.manual_seed(engine.SMOOTHER_SEED)
    predictions = []
    for chain_id in chain_ids:
        try:
            predictions.append(engine.predict_chain(cif_path(pdb_id), chain_id, *models, device, use_smoother=True))
        except Exception as e:
            print(f'WARNING {pdb_id} [{chain_id}]: {e}')
    with open(cache_path, 'wb') as f:
        pickle.dump(predictions, f)
    return predictions


def evaluate_entry(actual_binding_sites, actual_centers, clusters):
    """One record per actual pocket: DCC (all pockets), DCC of the top-N and top-N+K pockets, RRO.
    clusters come ranked from engine.cluster_chain_predictions()."""
    records = [{'dcc': float('inf'), 'dcc_N': float('inf'), 'dcc_N_plus_K': float('inf'), 'rro': None}
               for _ in actual_binding_sites]
    if not clusters:
        return records
    cluster_residues = [c['residues'] for c in clusters]
    predicted_centers = {j: c['atom_center'] for j, c in enumerate(clusters)}

    N = len(actual_binding_sites)
    matches = clustering_utils.compute_dcc_matched_rro(
        actual_binding_sites, actual_centers, predicted_centers, cluster_residues,
        dcc_hit_threshold=DCC_HIT_THRESHOLD)
    for record, center, match in zip(records, actual_centers, matches):
        distances = [np.linalg.norm(center - predicted_centers[j]) for j in range(len(clusters))]
        record.update(dcc=match['dcc'], rro=match['rro'],
                      dcc_N=min(distances[:N]), dcc_N_plus_K=min(distances[:N + K]))
    return records


def summarize(records):
    n = len(records)
    row = {'pockets': n}
    for key in ('dcc', 'dcc_N_plus_K', 'dcc_N'):
        values = np.array([r[key] for r in records])
        row[key] = (np.sum(values < 12) / n, np.sum(values < 4) / n)
    rros = [r['rro'] for r in records if r['rro'] is not None]
    row['rro'] = (np.mean(rros), np.median(rros))
    return row


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    engine._register_unpickle_classes()
    models = engine.load_models('cbs', '3B', Path(MODELS_DIR), device, use_smoother=True)

    single, multi = build_entries()
    results = {'single': [], 'multi': []}
    for subset, entries in (('single', single), ('multi', multi)):
        for i, (pdb_id, chain_ids, actual_binding_sites) in enumerate(entries):
            print(f'[{subset}] {pdb_id} [{",".join(chain_ids)}] ({i + 1}/{len(entries)})', flush=True)
            predictions = predict_entry(pdb_id, chain_ids, models)
            ca = ca_coordinates(pdb_id, chain_ids)
            actual_centers = [np.mean([ca[key] for key in pocket if key in ca], axis=0) for pocket in actual_binding_sites]
            clusters = engine.cluster_chain_predictions(cif_path(pdb_id), predictions)
            results[subset].extend(evaluate_entry(actual_binding_sites, actual_centers, clusters))

    with open(f'{OUTPUT_DIR}/engine-evaluation.pkl', 'wb') as f:
        pickle.dump(results, f)

    print('\nPublication (single-chain, per-chain clustering): '
          'DCC 0.7606 (0.2019) | N+K 0.7559 (0.1972) | N 0.7042 (0.1784) | RRO 0.5180 / 0.5455\n')
    print(f'{"set":<13}{"pockets":>8}  {"DCC<12 (<4)":<17}{"N+K<12 (<4)":<17}{"N<12 (<4)":<17}RRO mean / median')
    for subset, records in (('single', results['single']), ('multi', results['multi']),
                            ('single+multi', results['single'] + results['multi'])):
        row = summarize(records)
        cells = '  '.join(f'{row[k][0]:.4f} ({row[k][1]:.4f})' for k in ('dcc', 'dcc_N_plus_K', 'dcc_N'))
        print(f'{subset:<13}{row["pockets"]:>8}  {cells}  {row["rro"][0]:.4f} / {row["rro"][1]:.4f}')


if __name__ == '__main__':
    main()
