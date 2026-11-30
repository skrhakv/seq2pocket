#!/usr/bin/env python3
"""
smoothing-render.py - Goodsell-style "before / after" panels of the smoothing step of the
CBS model on CryptoBench test proteins.

  <id>_without.png   predicted pockets without smoothing, in blue
  <id>_with.png      predicted pockets with smoothing: residues the smoother added in green,
                     the rest of the pockets in blue

Predictions are read from data/predictions (computed in
src/clustering/atom-pocket-level-evaluation-cryptobench.ipynb):
  cbs-model-without-smoothing-with-clustering/<pdb>_<chain>.pkl   [pocket, ...]
  cbs-model-with-clustering/<pdb><chain>.pkl                      ([pocket, ...], added residues)
Residues there are zero-based indices into the observed residues of the chain, exactly as in
cryptoshow_utils.map_mmcif_numbering_to_auth: the i-th residue with a CA atom (element C) in
the chain of model 1 of data/cif_files/<pdb>.cif, read by biotite with author fields. They
are mapped the same way here (not by a fixed offset, which breaks on gaps and odd numbering).

Both panels of one protein use the same view and canvas, so they overlay exactly. Only the
predicted chain is drawn.

Requires numpy, scipy, pillow (the `seq2pocket` conda env) and goodsell-render.py
next to this file.

Examples
--------
  python smoothing-render.py                                  # 6isuA 5yqpA 7nlxA 7o1iA
  python smoothing-render.py 7nlxA --view="<9 numbers printed by a previous run>" --ppa 32
  python smoothing-render.py 6isuA --rotate y:30 --transparent
"""
import argparse
import importlib.util
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("goodsell", os.path.join(HERE, "goodsell-render.py"))
gs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gs)

ROOT = os.path.normpath(os.path.join(HERE, "../../.."))
CIF_FILES = os.path.join(ROOT, "data/cif_files")
PREDICTIONS = os.path.join(ROOT, "data/predictions")
WITHOUT_SMOOTHING = os.path.join(PREDICTIONS, "cbs-model-without-smoothing-with-clustering/{pdb}_{chain}.pkl")
WITH_SMOOTHING = os.path.join(PREDICTIONS, "cbs-model-with-clustering/{pdb}{chain}.pkl")
OUTDIR = os.path.join(ROOT, "data/visualizations/graphical-abstract/smoothing")
PROTEINS = ["6isuA", "5yqpA", "7nlxA", "7o1iA"]


def index_to_res_id(cif_path, chain):
    """Zero-based prediction index -> 'chain:auth_seq_id[ins_code]'. Same residue list as
    cryptoshow_utils (biotite get_structure(model=1, use_author_fields=True), first altloc,
    atoms named CA with element C in the chain), without depending on biotite."""
    import re
    tok = re.compile(r"'(?:[^']|'(?=\S))*'|\"(?:[^\"]|\"(?=\S))*\"|\S+")
    cols, out, model, prev = [], [], None, None
    with open(cif_path) as fh:
        for l in fh:
            if l.startswith("_atom_site."):
                cols.append(l.strip().split(".", 1)[1])
            elif cols:
                if l[:1] in "#_" or l.startswith("loop_") or not l.strip():
                    break
                d = dict(zip(cols, (t[1:-1] if t[:1] in "'\"" else t for t in tok.findall(l))))
                m = d.get("pdbx_PDB_model_num", "1")
                model = model or m
                if m != model or d.get("auth_asym_id", d["label_asym_id"]) != chain:
                    continue
                if d.get("auth_atom_id", d["label_atom_id"]) != "CA" or d.get("type_symbol", "").upper() != "C":
                    continue
                key = (d.get("auth_seq_id", d["label_seq_id"]), d.get("pdbx_PDB_ins_code", "?").strip("?."))
                if key == prev:                    # another altloc of the same residue
                    continue
                prev = key
                out.append(f"{chain}:{key[0]}{key[1]}")
    return out


def to_res_ids(indices, mapping, label):
    out = set()
    for i in map(int, indices):
        if not 0 <= i < len(mapping):
            sys.exit(f"{label}: index {i} outside the {len(mapping)} observed residues")
        out.add(mapping[i])
    return out


def resolve_view(arg, xyz, radius, group):
    if arg == "auto":
        return gs.auto_view(xyz, radius, group)
    num = [float(t) for t in arg.replace(",", " ").split()]
    if len(num) == 3:
        return gs.landscape(gs._frame(num), xyz)
    if len(num) == 9:
        R = np.array(num).reshape(3, 3)
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0:
            sys.exit("--view is not a proper rotation matrix (orthonormal, det = +1)")
        return R
    sys.exit("--view takes 'auto', 3 numbers (direction) or 9 numbers (rotation matrix)")


def render_protein(pid, a):
    pdb, chain = pid[:4].lower(), pid[4:]
    cif = os.path.join(CIF_FILES, f"{pdb}.cif")
    mapping = index_to_res_id(cif, chain)
    with open(WITHOUT_SMOOTHING.format(pdb=pdb, chain=chain), "rb") as fh:
        pockets_without = pickle.load(fh)
    with open(WITH_SMOOTHING.format(pdb=pdb, chain=chain), "rb") as fh:
        pockets_with, added = pickle.load(fh)

    without = set().union(*(to_res_ids(p, mapping, pid) for p in pockets_without))
    with_ = set().union(*(to_res_ids(p, mapping, pid) for p in pockets_with))
    added = to_res_ids(added, mapping, pid)

    S = gs.Structure(cif)
    protein = S.polymer & (S.chain == chain)
    missing = (without | with_ | added) - set(S.res_id[protein])
    if missing:
        sys.exit(f"{pid}: predicted residues not found in {cif}: {' '.join(sorted(missing, key=gs.res_key))}")
    fmt = lambda s: " ".join(r.partition(":")[2] for r in sorted(s, key=gs.res_key))
    print(f"== {pid}: {len(mapping)} observed residues")
    print(f"without smoothing: {len(pockets_without)} pockets, {len(without)} residues: {fmt(without)}")
    print(f"with smoothing:    {len(pockets_with)} pockets, {len(with_)} residues, of them added: {fmt(added)}")
    if added - with_:
        print(f"  note: added residues outside the smoothed pockets (shown green anyway): {fmt(added - with_)}")
    if without - with_:
        print(f"  note: residues of the unsmoothed pockets missing after smoothing: {fmt(without - with_)}")

    is_without = protein & np.isin(S.res_id, list(without))
    is_added = protein & np.isin(S.res_id, list(added))
    is_with = protein & np.isin(S.res_id, list(with_)) & ~is_added

    # one view and canvas for both panels, chosen on the smoothed prediction
    center = S.xyz[protein].mean(0)
    group = np.full(len(S.xyz), -1)
    group[is_with], group[is_added] = 0, 1
    R = resolve_view(a.view, S.xyz[protein] - center, S.radius[protein], group[protein])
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
        for mask, color in highlights:
            base[mask] = gs.rgb(color)
        colors = np.where((S.elem == "C")[:, None], base + (255 - base) * gs.CARBON_TINT, base)
        img = gs.render(v[protein], r[protein], colors[protein], part[protein], bounds, zrange, ppa=a.ppa,
                        ss=a.ss, fog=a.fog, transparent=a.transparent)
        path = os.path.join(a.outdir, f"{a.prefix}{pid}_{name}.png")
        img.save(path)
        print(f"wrote {path}")

    if a.plain:
        panel("plain", [])
    panel("without", [(is_without, a.pocket_color)])
    panel("with", [(is_with, a.pocket_color), (is_added, a.smoothing_color)])


def main(argv=None):
    p = argparse.ArgumentParser(description="Goodsell-style panels of CBS predictions without / with smoothing.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("proteins", nargs="*", default=PROTEINS, help="CryptoBench ids, e.g. 6isuA")
    p.add_argument("--outdir", default=OUTDIR)
    p.add_argument("--prefix", default="", help="prefix of the output file names")
    p.add_argument("--pocket-color", default="#4a6fd1", help="colour of the predicted pocket residues")
    p.add_argument("--smoothing-color", default="#3a9a5b", help="colour of the residues added by smoothing")
    p.add_argument("--plain", action="store_true", help="also write a panel with no highlights")
    p.add_argument("--protein-color", default="protein")
    p.add_argument("--view", default="auto",
                   help="'auto' (largest visible area of the smoothed prediction), 3 numbers (direction towards "
                        "the viewer) or 9 numbers (rotation matrix, as printed); write --view=\"...\"; "
                        "applies to every protein given")
    p.add_argument("--rotate", default="", help="extra rotation about the screen axes, e.g. 'y:30,x:-10' (degrees)")
    p.add_argument("--ppa", type=float, default=24, help="output pixels per Angstrom")
    p.add_argument("--ss", type=int, default=3, help="supersampling factor")
    p.add_argument("--fog", type=float, default=0.5, help="darkening of the rearmost atoms (0 = none)")
    p.add_argument("--transparent", action="store_true", help="transparent instead of white background")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    for pid in a.proteins:
        render_protein(pid, a)


if __name__ == "__main__":
    main()
