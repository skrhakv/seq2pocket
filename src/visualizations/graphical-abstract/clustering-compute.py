#!/usr/bin/env python3
"""
clustering-compute.py - DBSCAN clusters of the smoothed CBS predictions on the CryptoBench test
set, for comparison with the seq2pocket clustering (already stored in
data/predictions/cbs-model-with-clustering).

For every protein the predicted residues are the union of the stored seq2pocket pockets (= the
smoothed prediction that went into the seq2pocket clustering). They are clustered with
eval_utils.compute_clusters(method='dbscan') - the residue-level DBSCAN already in the codebase,
on the CA coordinates in data/coordinates/cryptobench, with its default eps / min_samples
(eval_utils.EPS, eval_utils.MIN_SAMPLES) unless given on the command line.

Outputs (in --outdir, default data/visualizations/graphical-abstract/clustering):
  clusters.json  {protein: {"predicted": [...], "seq2pocket": [[...], ...],
                            "dbscan": [[...], ...], "dbscan_noise": [...], "true": [[...], ...]}}
                 residues as zero-based indices (the numbering of the prediction pickles;
                 smoothing-render.py / clustering-render.py map them to author numbering)
  summary.csv    per protein: cluster counts, DBSCAN noise, agreement of the two clusterings
                 (adjusted Rand index) and how each method splits / merges the true pockets -
                 to pick examples for the figure

Run in the `cryptic-nn` conda env (eval_utils needs multipledispatch); see clustering-compute.sbatch.
"""
import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(ROOT, "src/utils"))
import eval_utils  # noqa: E402

PREDICTIONS = os.path.join(ROOT, "data/predictions/cbs-model-with-clustering")
COORDINATES = os.path.join(ROOT, "data/coordinates/cryptobench")
TRUE_SITES = os.path.join(ROOT, "data/data-extraction/cryptobench-clustered-binding-sites-without-ligysis.csv")
OUTDIR = os.path.join(ROOT, "data/visualizations/graphical-abstract/clustering")


def true_pocket_stats(true_pockets, clusters):
    """(true pockets touched by > 1 cluster, clusters touching > 1 true pocket)."""
    split = sum(sum(bool(set(t) & set(c)) for c in clusters) > 1 for t in true_pockets)
    merged = sum(sum(bool(set(t) & set(c)) for t in true_pockets) > 1 for c in clusters)
    return split, merged


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--outdir", default=OUTDIR)
    p.add_argument("--eps", type=float, default=eval_utils.EPS, help="DBSCAN eps (A, CA coordinates)")
    p.add_argument("--min-samples", type=int, default=eval_utils.MIN_SAMPLES, help="DBSCAN min_samples")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)

    true_sites, _ = eval_utils.read_test_binding_residues(TRUE_SITES)
    true_sites = {k.replace("_", ""): [sorted(int(r.split("_")[1]) for r in pocket) for pocket in v]
                  for k, v in true_sites.items()}

    out, rows = {}, []
    for f in sorted(os.listdir(PREDICTIONS)):
        if not f.endswith(".pkl"):
            continue
        pid = f[:-4]
        with open(os.path.join(PREDICTIONS, f), "rb") as fh:
            pockets, _ = pickle.load(fh)
        seq2pocket = [sorted(map(int, pk)) for pk in pockets if len(pk)]
        predicted = sorted(set().union(*map(set, seq2pocket)))
        coords = np.load(os.path.join(COORDINATES, f"{pid}.npy"))

        scores = np.zeros(len(coords))
        scores[predicted] = 1.0
        labels = eval_utils.compute_clusters(coords, scores, eps=a.eps, min_samples=a.min_samples, method="dbscan")
        dbscan = [np.where(labels == k)[0].tolist() for k in sorted(set(labels[predicted]) - {-1})]
        noise = [i for i in predicted if labels[i] == -1]

        # agreement of the two clusterings on the predicted residues (DBSCAN noise: one label each)
        s2p_label = {r: k for k, pk in enumerate(seq2pocket) for r in pk}
        db_label = [labels[i] if labels[i] >= 0 else -(i + 2) for i in predicted]
        ari = adjusted_rand_score([s2p_label[i] for i in predicted], db_label) if len(predicted) > 1 else 1.0

        true = true_sites.get(pid, [])
        s2p_split, s2p_merged = true_pocket_stats(true, seq2pocket)
        db_split, db_merged = true_pocket_stats(true, dbscan)
        out[pid] = {"predicted": predicted, "seq2pocket": seq2pocket, "dbscan": dbscan,
                    "dbscan_noise": noise, "true": true}
        rows.append({"protein": pid, "residues": len(coords), "predicted": len(predicted),
                     "true_pockets": len(true), "seq2pocket_clusters": len(seq2pocket),
                     "dbscan_clusters": len(dbscan), "dbscan_noise": len(noise), "ari": round(ari, 3),
                     "seq2pocket_split_true": s2p_split, "seq2pocket_merged_true": s2p_merged,
                     "dbscan_split_true": db_split, "dbscan_merged_true": db_merged})
        print(f"{pid}: {len(predicted)} predicted, seq2pocket {len(seq2pocket)} / DBSCAN {len(dbscan)} clusters "
              f"(+{len(noise)} noise), ARI {ari:.2f}", flush=True)

    with open(os.path.join(a.outdir, "clusters.json"), "w") as fh:
        json.dump({"dbscan_eps": a.eps, "dbscan_min_samples": a.min_samples, "proteins": out}, fh)
    with open(os.path.join(a.outdir, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} proteins to {a.outdir}/clusters.json and summary.csv "
          f"(DBSCAN eps={a.eps}, min_samples={a.min_samples})")


if __name__ == "__main__":
    main()
