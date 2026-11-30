#!/usr/bin/env python3
"""
enhanced-scpdb-render.py - Goodsell-style "before / after" panels of the scPDB enhancement
for endothiapepsin (4Y45, chain A), the example of ../poster/endothiapepsin_multisite_ligands.pml.

  original.png   scPDB as distributed: only the binding site of the primary ligand
                 (F91 A:405, the active-site cleft) is highlighted
  enhanced.png   enhanced scPDB: the primary site plus the sites of all other ligands -
                 the second native F91 copy and the ligands transplanted from other
                 conformations (PDB entries of the same crystal series) - one colour per
                 pocket (new sites sharing residues, e.g. RDM and RDY, form one pocket)

Binding-site residues are not taken from any annotation: every ligand is placed into the
4Y45 frame (sources superposed on chain A CA atoms) and the residues of 4Y45 chain A with a
heavy atom within --cutoff (4.5 A) of a ligand heavy atom are highlighted. Residues shared
by two pockets keep the colour of the first one (the primary site comes first).

Both panels use the same view and canvas, so they overlay exactly. The merged complex
(4Y45 chain A + all ligands) is also written as a PDB file for inspection in PyMOL.

Requires numpy, scipy, pillow (e.g. the `seq2pocket` conda env) and goodsell-render.py
next to this file. Structures are downloaded from RCSB into
data/visualizations/graphical-abstract/structures/ on the first run (see --structures).

Examples
--------
  python enhanced-scpdb-render.py                        # original.png, enhanced.png
  python enhanced-scpdb-render.py --ligands --prefix lig_ # also draw the ligands
  python enhanced-scpdb-render.py --new-color teal       # all new pockets in one colour
  python enhanced-scpdb-render.py --view="<9 numbers printed by a previous run>" --ppa 32
"""
import argparse
import importlib.util
import os
import sys
import urllib.request

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
STRUCTURES = os.path.normpath(os.path.join(HERE, "../../../data/visualizations/graphical-abstract/structures"))
_spec = importlib.util.spec_from_file_location("goodsell", os.path.join(HERE, "goodsell-render.py"))
gs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gs)

# ----------------------------------------------------------------------------- the example
REFERENCE, CHAIN = "4y45", "A"
PRIMARY = ("F91", "405")          # the ligand scPDB kept: its site matches full_scPDB.csv (active-site cleft)
NATIVE_OTHER = [("F91", "406")]   # further ligands of the reference entry that scPDB dropped
# (source entry, ligand, residues lining its pocket in the source) - as in the poster PML;
# the pocket residues only pick the right ligand copy when the source has several
TRANSPLANTS = [
    ("5rbx", "R9J", "202 210 212 213 214 228 230 231"),
    ("5rbt", "RA7", "233 236 237 242 243 244 251"),
    ("5rca", "RDJ", "129 130 131 132 143 145 146 149 190 319 320 321 323"),
    ("5rcb", "RDM", "184 185 186 187 267 322 324"),
    ("5rcd", "RDY", "185 186 187 322 324"),
    ("5rbs", "R8V", "61 62 67 68 69 90"),
]
# scPDB site of 4y45 as distributed (data/data-extraction/full_scPDB.csv), used as a check only
SCPDB_SITE = set("10 11 15 16 17 33 35 37 38 79 80 81 83 84 115 116 119 122 125 219 221 222 223".split())
POCKET_CUTOFF = 5.0               # A, ligand copy must touch the listed pocket residues
# colours of the new pockets (primary site: --original-color); no red / green next to orange / teal
POCKET_COLORS = ["purple", "teal", "yellow", "blue", "#D16BA5", "#8CB33F"]
LIGAND_SHADE = 0.45               # ligands: pocket colour mixed this far towards the outline colour


# ----------------------------------------------------------------------------- structures
def fetch(pdb_id, folder):
    path = os.path.join(folder, f"{pdb_id}.pdb")
    if not os.path.exists(path):
        os.makedirs(folder, exist_ok=True)
        print(f"downloading {pdb_id.upper()} ...")
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb", path)
    return gs.Structure(path)


def residue_number(S):
    return np.array([r.partition(":")[2] for r in S.res_id])


def kabsch(P, Q):
    """Rotation R and translation t minimising |P @ R.T + t - Q|."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - pc @ R.T


def superpose(src, ref):
    """Transform src coordinates onto ref by the CA atoms of CHAIN matched by residue id."""
    def ca(S):
        m = (S.name == "CA") & S.polymer & (S.chain == CHAIN)
        return dict(zip(S.res_id[m], S.xyz[m]))
    a, b = ca(src), ca(ref)
    common = sorted(set(a) & set(b))
    P, Q = np.array([a[k] for k in common]), np.array([b[k] for k in common])
    R, t = kabsch(P, Q)
    rmsd = np.sqrt(((P @ R.T + t - Q) ** 2).sum(1).mean())
    return src.xyz @ R.T + t, rmsd, len(common)


def pick_ligand(S, resn, pocket):
    """Atom mask of the copies of `resn` in CHAIN with an atom within POCKET_CUTOFF of the pocket residues."""
    lig = (S.resn == resn) & ~S.polymer & (S.chain == CHAIN)
    pocket_atoms = S.polymer & (S.chain == CHAIN) & np.isin(residue_number(S), pocket.split())
    if not lig.any() or not pocket_atoms.any():
        sys.exit(f"{resn}: ligand or pocket residues not found")
    near = cKDTree(S.xyz[pocket_atoms]).query(S.xyz[lig], distance_upper_bound=POCKET_CUTOFF)[0] < np.inf
    copies = set(S.res_id[lig][near])
    if not copies:
        sys.exit(f"{resn}: no copy within {POCKET_CUTOFF} A of residues {pocket}")
    return lig & np.isin(S.res_id, list(copies))


def pdb_line(serial, het, name, resn, chain, resi, xyz, el):
    name = f" {name:<3}" if len(name) < 4 and len(el) == 1 else f"{name:<4}"
    return (f"{'HETATM' if het else 'ATOM  '}{serial:5d} {name} {resn:>3} {chain}{resi:>4}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {el:>2}\n")


def build_complex(folder, out_pdb):
    """4Y45 chain A + its F91 copies + transplanted ligands -> PDB file; returns the ligand list
    [(label, resn, resi in the output file, is_primary)]."""
    ref = fetch(REFERENCE, folder)
    resi = residue_number(ref)
    native = [PRIMARY] + NATIVE_OTHER
    keep = (ref.chain == CHAIN) & (ref.polymer | np.isin([f"{n}:{r}" for n, r in zip(ref.resn, resi)],
                                                         [f"{n}:{r}" for n, r in native]))
    atoms = [(not ref.polymer[i], ref.name[i], ref.resn[i], CHAIN, resi[i], ref.xyz[i], ref.elem[i])
             for i in np.where(keep)[0]]
    ligands = [(f"{n} {CHAIN}:{r} ({REFERENCE.upper()})", n, r, (n, r) == PRIMARY) for n, r in native]
    next_resi = 501
    for source, resn, pocket in TRANSPLANTS:
        src = fetch(source, folder)
        xyz, rmsd, n_ca = superpose(src, ref)
        lig = pick_ligand(src, resn, pocket)
        for copy in sorted(set(src.res_id[lig]), key=gs.res_key):
            m = lig & (src.res_id == copy)
            atoms += [(True, src.name[i], resn, CHAIN, str(next_resi), xyz[i], src.elem[i]) for i in np.where(m)[0]]
            ligands.append((f"{resn} {copy} ({source.upper()})", resn, str(next_resi), False))
            print(f"{source.upper()} -> {REFERENCE.upper()}: CA RMSD {rmsd:.2f} A over {n_ca} residues; "
                  f"{resn} {copy}: {m.sum()} atoms, written as {CHAIN}:{next_resi}")
            next_resi += 1
    with open(out_pdb, "w") as fh:
        fh.write(f"REMARK   enhanced scPDB example: {REFERENCE.upper()} chain {CHAIN} + "
                 f"ligands from {', '.join(s.upper() for s, _, _ in TRANSPLANTS)} (superposed)\n")
        for k, a in enumerate(atoms, 1):
            fh.write(pdb_line(k, *a))
        fh.write("END\n")
    print(f"wrote {out_pdb} ({len(atoms)} atoms)")
    return ligands


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description="Goodsell-style panels of the original vs. enhanced scPDB binding sites.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--outdir", default=HERE)
    p.add_argument("--prefix", default="", help="prefix of the output file names")
    p.add_argument("--structures", default=STRUCTURES, help="download / cache folder")
    p.add_argument("--cutoff", type=float, default=4.5, help="heavy-atom distance (A) that defines binding residues")
    p.add_argument("--original-color", default="orange", help="colour of the scPDB (primary) site")
    p.add_argument("--pocket-colors", default=",".join(POCKET_COLORS),
                   help="comma-separated colours of the new pockets, in the order they are printed (cycled if too few)")
    p.add_argument("--new-color", default=None, help="one colour for all new pockets instead of --pocket-colors")
    p.add_argument("--ligands", nargs="?", const="pocket", default=None, metavar="COLOR",
                   help="also draw the ligands (only the primary one in the original panel), in this colour; "
                        "'pocket' (default) = a darker shade of each pocket's colour")
    p.add_argument("--plain", action="store_true", help="also write a panel with no highlights")
    p.add_argument("--protein-color", default="protein")
    p.add_argument("--view", default="auto",
                   help="'auto' (largest visible area of all sites), 3 numbers (direction towards the viewer) "
                        "or 9 numbers (rotation matrix, as printed); write --view=\"...\"")
    p.add_argument("--rotate", default="", help="extra rotation about the screen axes, e.g. 'y:30,x:-10' (degrees)")
    p.add_argument("--ppa", type=float, default=24, help="output pixels per Angstrom")
    p.add_argument("--ss", type=int, default=3, help="supersampling factor")
    p.add_argument("--fog", type=float, default=0.5, help="darkening of the rearmost atoms (0 = none)")
    p.add_argument("--transparent", action="store_true", help="transparent instead of white background")
    a = p.parse_args(argv)
    os.makedirs(a.outdir, exist_ok=True)
    out = lambda name: os.path.join(a.outdir, a.prefix + name)

    complex_pdb = out("enhanced_complex.pdb")
    ligands = build_complex(a.structures, complex_pdb)
    S = gs.Structure(complex_pdb)
    protein = S.polymer & (S.chain == CHAIN)

    # binding sites: residues within the cutoff of each ligand copy
    sites = []                                     # (label, ligand atom mask, residue set, is_primary)
    for label, resn, resi, is_primary in ligands:
        m = (S.res_id == f"{CHAIN}:{resi}") & (S.resn == resn) & ~S.polymer
        site = gs.binding_site(S, protein, m, a.cutoff)
        sites.append((label, m, site, is_primary))
        print(f"{'primary' if is_primary else 'new':8s} {label:28s} {len(site):3d} residues: "
              + " ".join(r.partition(":")[2] for r in sorted(site, key=gs.res_key)))
    lig_mask = np.any([m for _, m, _, _ in sites], axis=0)

    # pockets: the primary site, plus the new sites merged while they share residues (e.g. RDM + RDY)
    primary = [(m, site) for _, m, site, p in sites if p]
    pockets = [{"labels": ["scPDB: " + " + ".join(l for l, *_, p in sites if p)],
                "lig": np.any([m for m, _ in primary], axis=0), "res": set().union(*(s for _, s in primary))}]
    new = [{"labels": [l], "lig": m, "res": set(site)} for l, m, site, p in sites if not p]
    merged = True
    while merged:
        merged = False
        for i in range(len(new)):
            for j in range(i + 1, len(new)):
                if new[i]["res"] & new[j]["res"]:
                    new[i]["labels"] += new[j]["labels"]
                    new[i]["lig"] = new[i]["lig"] | new[j]["lig"]
                    new[i]["res"] |= new.pop(j)["res"]
                    merged = True
                    break
            if merged:
                break
    pockets += new
    palette = [c.strip() for c in a.pocket_colors.split(",") if c.strip()]
    for k, pk in enumerate(pockets):
        pk["color"] = a.original_color if k == 0 else a.new_color or palette[(k - 1) % len(palette)]
        others = set().union(*(q["res"] for q in pockets[:k]))  # shared residues keep the earlier colour
        pk["mask"] = protein & np.isin(S.res_id, list(pk["res"] - others))
        print(f"pocket {k} {pk['color']:>8s}: {len(pk['res'] - others):3d} residues  " + " + ".join(pk["labels"]))
    found = {r.partition(":")[2] for r in pockets[0]["res"]}
    print(f"primary site vs. full_scPDB.csv: {len(found & SCPDB_SITE)} shared, "
          f"{len(found - SCPDB_SITE)} only here, {len(SCPDB_SITE - found)} only in scPDB")
    n_new = len(set().union(*(pk["res"] for pk in new)) - pockets[0]["res"])
    print(f"enhancement adds {len(new)} pockets with {n_new} residues to the {len(pockets[0]['res'])} of the scPDB site")

    # one view and canvas for all panels: view from protein + all sites, canvas from protein + all ligands
    center = S.xyz[protein].mean(0)
    if a.view == "auto":
        group = np.full(len(S.xyz), -1)
        for k, pk in enumerate(pockets):
            group[pk["mask"]] = k
        R = gs.auto_view(S.xyz[protein] - center, S.radius[protein], group[protein])
    else:
        num = [float(t) for t in a.view.replace(",", " ").split()]
        if len(num) == 3:
            R = gs.landscape(gs._frame(num), S.xyz[protein] - center)
        elif len(num) == 9:
            R = np.array(num).reshape(3, 3)
            if not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0:
                sys.exit("--view is not a proper rotation matrix (orthonormal, det = +1)")
        else:
            sys.exit("--view takes 'auto', 3 numbers (direction) or 9 numbers (rotation matrix)")
    for step in filter(None, a.rotate.split(",")):
        axis, _, deg = step.partition(":")
        R = gs._rot(axis.strip().lower(), float(deg)) @ R
    print(f'--view="{",".join(f"{x:.5f}" for x in R.ravel())}"')

    v, r = (S.xyz - center) @ R.T, S.radius
    frame = protein | lig_mask
    bounds = ((v[frame, 0] - r[frame]).min(), (v[frame, 0] + r[frame]).max(),
              (v[frame, 1] - r[frame]).min(), (v[frame, 1] + r[frame]).max())
    zrange = (v[protein, 2].min(), v[protein, 2].max())
    part = np.where(lig_mask, 1000, 0)                # ligands are outlined against the protein

    def panel(name, shown):
        base = np.tile(gs.rgb(a.protein_color), (len(S.xyz), 1))
        draw = protein.copy()
        for pk in shown:
            base[pk["mask"]] = gs.rgb(pk["color"])
            if a.ligands:
                c = gs.rgb(pk["color"])
                base[pk["lig"]] = c + (gs.rgb(gs.LINE) - c) * LIGAND_SHADE if a.ligands == "pocket" else gs.rgb(a.ligands)
                draw |= pk["lig"]
        colors = np.where((S.elem == "C")[:, None], base + (255 - base) * gs.CARBON_TINT, base)
        img = gs.render(v[draw], r[draw], colors[draw], part[draw], bounds, zrange, ppa=a.ppa, ss=a.ss,
                        fog=a.fog, transparent=a.transparent)
        img.save(out(name))
        print(f"wrote {out(name)}")

    if a.plain:
        panel("plain.png", [])
    panel("original.png", pockets[:1])
    panel("enhanced.png", pockets)


if __name__ == "__main__":
    main()
