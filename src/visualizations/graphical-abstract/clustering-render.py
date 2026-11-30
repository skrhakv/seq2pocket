#!/usr/bin/env python3
"""
clustering-render.py - Goodsell-style panels of the clustering step on CryptoBench test proteins.

  <id>_predicted.png    all positively predicted (smoothed) residues, in blue
  <id>_dbscan.png       the same residues clustered by DBSCAN (eval_utils.compute_clusters),
                        one colour per cluster; residues DBSCAN leaves unassigned in grey
  <id>_seq2pocket.png   the same residues clustered by seq2pocket, one colour per cluster

Clusters are read from data/visualizations/graphical-abstract/clustering/clusters.json
(written by clustering-compute.py; seq2pocket clusters are the stored ones from
data/predictions/cbs-model-with-clustering). Residue indices are mapped to author numbering
exactly as in smoothing-render.py. Clusters are coloured largest first. All three panels of a
protein share one view and canvas, so they overlay exactly. Backgrounds are transparent
unless --opaque is given.

Requires numpy, scipy, pillow (the `seq2pocket` conda env) and goodsell-render.py /
smoothing-render.py next to this file. Several proteins: render-clustering-candidates.sh.

Examples
--------
  python clustering-render.py 2i3aD 5ey7B
  python clustering-render.py 2i3aD --view="<9 numbers printed by a previous run>" --rotate y:20
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("smoothing_render", os.path.join(HERE, "smoothing-render.py"))
sr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sr)
gs = sr.gs

CLUSTERS = os.path.join(sr.ROOT, "data/visualizations/graphical-abstract/clustering/clusters.json")
OUTDIR = os.path.join(sr.ROOT, "data/visualizations/graphical-abstract/clustering/panels")
# cluster colours, largest cluster first (cycled if there are more clusters)
CLUSTER_COLORS = ["orange", "purple", "teal", "yellow", "#D16BA5", "#8CB33F", "red", "#4a6fd1",
                  "#9C6B3F", "#5FB7D4"]


def main(argv=None):
    p = argparse.ArgumentParser(description="Goodsell-style panels: predicted residues, DBSCAN and seq2pocket clusters.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("proteins", nargs="+", help="CryptoBench ids, e.g. 2i3aD")
    p.add_argument("--clusters", default=CLUSTERS, help="clusters.json from clustering-compute.py")
    p.add_argument("--outdir", default=OUTDIR)
    p.add_argument("--prefix", default="", help="prefix of the output file names")
    p.add_argument("--predicted-color", default="#4a6fd1", help="colour of the predicted residues (first panel)")
    p.add_argument("--cluster-colors", default=",".join(CLUSTER_COLORS),
                   help="comma-separated cluster colours, largest cluster first (cycled)")
    p.add_argument("--noise-color", default="grey", help="DBSCAN unassigned residues ('protein' = not highlighted)")
    p.add_argument("--protein-color", default="protein")
    p.add_argument("--view", default="auto",
                   help="'auto' (largest visible area of the predicted residues), 3 numbers or 9 numbers "
                        "(rotation matrix, as printed); write --view=\"...\"; applies to every protein given")
    p.add_argument("--rotate", default="", help="extra rotation about the screen axes, e.g. 'y:30,x:-10' (degrees)")
    p.add_argument("--ppa", type=float, default=24, help="output pixels per Angstrom")
    p.add_argument("--ss", type=int, default=3, help="supersampling factor")
    p.add_argument("--fog", type=float, default=0.5, help="darkening of the rearmost atoms (0 = none)")
    p.add_argument("--opaque", action="store_true", help="white instead of transparent background")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    with open(a.clusters) as fh:
        data = json.load(fh)
    palette = [c.strip() for c in a.cluster_colors.split(",") if c.strip()]
    for pid in a.proteins:
        if pid not in data["proteins"]:
            sys.exit(f"{pid} not in {a.clusters}")
        render_protein(pid, data["proteins"][pid], palette, a)


def render_protein(pid, d, palette, a):
    pdb, chain = pid[:4].lower(), pid[4:]
    cif = os.path.join(sr.CIF_FILES, f"{pdb}.cif")
    mapping = sr.index_to_res_id(cif, chain)
    predicted = sr.to_res_ids(d["predicted"], mapping, pid)
    dbscan = sorted((sr.to_res_ids(c, mapping, pid) for c in d["dbscan"]), key=len, reverse=True)
    seq2pocket = sorted((sr.to_res_ids(c, mapping, pid) for c in d["seq2pocket"]), key=len, reverse=True)
    noise = sr.to_res_ids(d["dbscan_noise"], mapping, pid)

    S = gs.Structure(cif)
    protein = S.polymer & (S.chain == chain)
    missing = predicted - set(S.res_id[protein])
    if missing:
        sys.exit(f"{pid}: predicted residues not found in {cif}: {' '.join(sorted(missing, key=gs.res_key))}")
    fmt = lambda s: " ".join(r.partition(":")[2] for r in sorted(s, key=gs.res_key))
    print(f"== {pid}: {len(predicted)} predicted residues: {fmt(predicted)}")
    for name, clusters in (("DBSCAN", dbscan), ("seq2pocket", seq2pocket)):
        print(f"{name}: {len(clusters)} clusters")
        for k, c in enumerate(clusters):
            print(f"  {palette[k % len(palette)]:>8s}: {len(c):3d} residues  {fmt(c)}")
    print(f"DBSCAN unassigned ({a.noise_color}): {len(noise)} residues  {fmt(noise)}")
    mask = lambda res: protein & np.isin(S.res_id, list(res))

    # one view and canvas for all panels, chosen on the predicted residues
    center = S.xyz[protein].mean(0)
    group = np.full(len(S.xyz), -1)
    group[mask(predicted)] = 0
    R = sr.resolve_view(a.view, S.xyz[protein] - center, S.radius[protein], group[protein])
    for step in filter(None, a.rotate.split(",")):
        axis, _, deg = step.partition(":")
        R = gs._rot(axis.strip().lower(), float(deg)) @ R
    print(f'--view="{",".join(f"{x:.5f}" for x in R.ravel())}"')

    v, r = (S.xyz - center) @ R.T, S.radius
    bounds = ((v[protein, 0] - r[protein]).min(), (v[protein, 0] + r[protein]).max(),
              (v[protein, 1] - r[protein]).min(), (v[protein, 1] + r[protein]).max())
    zrange = (v[protein, 2].min(), v[protein, 2].max())
    part = np.zeros(len(S.xyz), int)

    def panel(name, highlights):
        base = np.tile(gs.rgb(a.protein_color), (len(S.xyz), 1))
        for res, color in highlights:
            base[mask(res)] = gs.rgb(color)
        colors = np.where((S.elem == "C")[:, None], base + (255 - base) * gs.CARBON_TINT, base)
        img = gs.render(v[protein], r[protein], colors[protein], part[protein], bounds, zrange, ppa=a.ppa,
                        ss=a.ss, fog=a.fog, transparent=not a.opaque)
        path = os.path.join(a.outdir, f"{a.prefix}{pid}_{name}.png")
        img.save(path)
        print(f"wrote {path}")

    clustered = lambda clusters: [(c, palette[k % len(palette)]) for k, c in enumerate(clusters)]
    panel("predicted", [(predicted, a.predicted_color)])
    panel("dbscan", [(noise, a.noise_color)] + clustered(dbscan))
    panel("seq2pocket", clustered(seq2pocket))


if __name__ == "__main__":
    main()
