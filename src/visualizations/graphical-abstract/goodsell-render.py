#!/usr/bin/env python3
"""
goodsell_render.py - flat-colour, outlined space-filling pictures of proteins in
the style of David Goodsell's "Molecule of the Month" illustrations (cf. his
program Illustrate; Goodsell, Autin & Olson, Structure 2019), with binding-site
residues highlighted.
 
  * every heavy atom is a van der Waals sphere with one flat colour
    (carbons a lighter tint of the base colour, other elements the base colour)
  * dark outlines are drawn only at depth discontinuities, so bonded atoms
    merge into blobs and a line tapers out where two spheres intersect
  * atoms are darkened with distance from the viewer (depth cue), no lighting
 
Requires numpy, scipy and pillow. Reads PDB or mmCIF (first model, no H, no water).
 
Examples
--------
  # residues with a heavy atom within 4.5 A of any HEM copy, in orange;
  # the three commands give the same view and canvas, so the panels overlay
  python goodsell_render.py 4hhb.pdb --site HEM --plain  -o hb_plain.png
  python goodsell_render.py 4hhb.pdb --site HEM          -o hb_site.png
  python goodsell_render.py 4hhb.pdb --site HEM --ligand -o hb_heme.png
 
  # look along a chosen direction (file coordinates) instead of the automatic view
  python goodsell_render.py 4hhb.pdb --site HEM --view="0,0,-1" -o hb_side.png
 
  # one chain, explicit residue sets in several colours, reusing a printed view
  python goodsell_render.py 4hhb.pdb --chains A --view="<9 numbers printed by a run>" \\
      --highlight "orange=A:58,87" --highlight "purple=A:91-98" -o panel.png
 
  # the hemoglobin panels: tetramer seen perpendicular to its dyad (two heme pockets face
  # the viewer), and the alpha subunit in that orientation, turned 10 degrees
  V="-1,0,0,0,1,0,0,0,-1"
  python goodsell_render.py 4hhb.pdb --site HEM --view="$V" --ppa 32 [--plain | --ligand]
  python goodsell_render.py 4hhb.pdb --chains A --site HEM --view="$V" --rotate y:-10 --ppa 48 [--plain | --ligand]
"""
import argparse
import math
import os
import re
import sys
 
import numpy as np
from PIL import Image, PngImagePlugin
from scipy import ndimage
from scipy.spatial import cKDTree
 
# ----------------------------------------------------------------------------- style
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "SE": 1.90,
       "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98,
       "FE": 1.70, "ZN": 1.39, "MG": 1.73, "CA": 1.97, "MN": 1.73, "CU": 1.40,
       "NA": 2.27, "K": 2.75, "NI": 1.63, "CO": 1.70}
COLORS = {"protein": "#BDCCE4", "orange": "#E76F40", "purple": "#8662BF",
          "yellow": "#F5C734", "teal": "#2A9D8F", "green": "#3F9E6E",
          "red": "#CF3B45", "blue": "#3F78C4", "grey": "#8C929E"}
LINE = "#2A3244"          # outline colour
CARBON_TINT = 0.30        # carbons: base colour mixed this far towards white
FOG_GAMMA = 2.5           # >1 keeps the front half of the molecule almost undarkened
WATER = {"HOH", "DOD", "WAT", "H2O"}
SPECK = 0.35              # isolated outline fragments shorter than this (A) are dropped
MAX_PIXELS = 64e6         # supersampled canvas limit (about 3 GB of RAM)
 
 
def rgb(c):
    c = COLORS.get(c, c).lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", c):
        sys.exit(f"unknown colour '{c}' (use a hex code or one of: {', '.join(COLORS)})")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], float)
 
 
# ----------------------------------------------------------------------------- input
def _lines(path):
    with open(path) as fh:
        return fh.readlines()
 
 
def read_pdb(path):
    rows, seen = [], set()
    for l in _lines(path):
        rec = l[:6]
        if rec == "ENDMDL":
            break                              # first model only
        if rec not in ("ATOM  ", "HETATM"):
            continue
        el = l[76:78].strip().upper()
        if not el:                             # no element column: derive it from the atom name
            n = l[12:16]
            el = n[1:2].upper() if n[:1] in " 0123456789" else re.sub(r"[^A-Z]", "", n[:2].upper())
        key = (l[21], l[22:27], l[17:20], l[12:16])
        if el in ("H", "D") or key in seen:    # no hydrogens; first alternate location only
            continue
        seen.add(key)
        rows.append((rec == "HETATM", l[12:16].strip(), l[17:20].strip(), l[21].strip(),
                     l[22:27].strip(), float(l[30:38]), float(l[38:46]), float(l[46:54]), el))
    return rows
 
 
def read_cif(path):
    """Minimal reader for the _atom_site loop of an mmCIF file (author chain ids and numbering)."""
    tok = re.compile(r"'(?:[^']|'(?=\S))*'|\"(?:[^\"]|\"(?=\S))*\"|\S+")
    cols, rows, seen, model = [], [], set(), None
    for l in _lines(path):
        if l.startswith("_atom_site."):
            cols.append(l.strip().split(".", 1)[1])
        elif cols:
            if l[:1] in "#_" or l.startswith("loop_") or not l.strip():
                break
            d = dict(zip(cols, (t[1:-1] if t[:1] in "'\"" else t for t in tok.findall(l))))
            m = d.get("pdbx_PDB_model_num", "1")
            model = model or m
            name = d.get("auth_atom_id") or d["label_atom_id"]
            el = d.get("type_symbol", "").upper() or re.sub(r"[^A-Za-z]", "", name)[:1].upper()
            chain = d.get("auth_asym_id") or d["label_asym_id"]
            resn = d.get("auth_comp_id") or d["label_comp_id"]
            seq = (d.get("auth_seq_id") or d["label_seq_id"]) + d.get("pdbx_PDB_ins_code", "?").strip("?.")
            key = (chain, seq, resn, name)
            if m != model or el in ("H", "D") or key in seen:
                continue
            seen.add(key)
            rows.append((d["group_PDB"] == "HETATM", name, resn, chain, seq,
                         float(d["Cartn_x"]), float(d["Cartn_y"]), float(d["Cartn_z"]), el))
    return rows
 
 
class Structure:
    """Heavy atoms as numpy arrays; res_id is 'chain:number[insertion code]'."""
 
    def __init__(self, path):
        rows = read_cif(path) if path.lower().endswith((".cif", ".mmcif")) else read_pdb(path)
        rows = [r for r in rows if r[2] not in WATER]
        if not rows:
            sys.exit(f"no atoms read from {path}")
        het, self.name, self.resn, self.chain, resi, x, y, z, self.elem = map(np.array, zip(*rows))
        self.xyz = np.c_[x, y, z].astype(float)
        self.radius = np.array([VDW.get(e, 1.70) for e in self.elem])
        self.res_id = np.array([f"{c}:{r}" for c, r in zip(self.chain, resi)])
        # HETATM residues covalently linked into a chain (MSE, SEP, modified bases ...) are polymer
        bb = np.where(np.isin(self.name, ["N", "C", "P", "O3'"]))[0]
        pairs = cKDTree(self.xyz[bb]).query_pairs(1.8, output_type="ndarray") if len(bb) else np.zeros((0, 2), int)
        i, j = bb[pairs[:, 0]], bb[pairs[:, 1]]
        link = (self.res_id[i] != self.res_id[j]) & (self.name[i] != self.name[j])
        linked = np.isin(self.res_id, np.r_[self.res_id[i[link]], self.res_id[j[link]]])
        self.polymer = ~het.astype(bool) | linked
 
 
def res_key(res_id):
    chain, _, r = res_id.partition(":")
    m = re.match(r"-?\d+", r)
    return chain, int(m.group()) if m else 0, r
 
 
def parse_selection(spec):
    """'A:10,12,20-25,52A;B:5'  ->  set of 'chain:resi' strings."""
    out = set()
    for part in filter(None, (p.strip() for p in spec.split(";"))):
        chain, _, items = part.partition(":")
        for item in filter(None, items.split(",")):
            m = re.fullmatch(r"\s*(-?\d+)(?:-(-?\d+)|([A-Za-z]))?\s*", item)
            if not m:
                sys.exit(f"cannot parse residue selection '{item}' in '{spec}'")
            if m.group(3):                         # single residue with insertion code
                out.add(f"{chain}:{m.group(1)}{m.group(3)}")
            else:
                a, b = int(m.group(1)), int(m.group(2) or m.group(1))
                out.update(f"{chain}:{i}" for i in range(a, b + 1))
    return out
 
 
def binding_site(S, polymer, ligand, cutoff):
    """Residues of `polymer` with a heavy atom within `cutoff` A of the `ligand` atoms (boolean masks)."""
    idx = np.where(polymer)[0]
    hits = cKDTree(S.xyz[idx]).query_ball_point(S.xyz[ligand], cutoff)
    return {S.res_id[idx[i]] for lst in hits for i in lst}
 
 
# ----------------------------------------------------------------------------- view
# A view is a proper rotation R; view coordinates are xyz @ R.T with x to the right,
# y up and z towards the viewer (right-handed, so the picture is never mirrored).
def _rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    i, j = [(1, 2), (2, 0), (0, 1)]["xyz".index(axis)]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R
 
 
def _frame(d):
    """Rotation whose third row (the direction towards the viewer) is d."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    a = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    return np.array([a, np.cross(d, a), d])
 
 
def landscape(R, xyz):
    """Rotate in the image plane so that the longest projected extent is horizontal."""
    w, vec = np.linalg.eigh(np.cov((xyz @ R.T)[:, :2].T))
    return _rot("z", -math.degrees(math.atan2(vec[1, -1], vec[0, -1]))) @ R
 
 
def visible_area(v, radius, groups, res=2.0):
    """Pixels (at `res` px/A) in which each group (int >= 0 per atom, -1 = none) is frontmost."""
    R = int(math.ceil(radius.max() * res))
    oy, ox = [a.ravel() for a in np.mgrid[-R:R + 1, -R:R + 1]]
    px, py = (v[:, 0] - v[:, 0].min() + 3) * res, (v[:, 1] - v[:, 1].min() + 3) * res
    W = int(px.max()) + R + 3
    X, Y = px.astype(int)[:, None] + ox[None, :], py.astype(int)[:, None] + oy[None, :]
    h2 = radius[:, None] ** 2 - ((X + 0.5 - px[:, None]) ** 2 + (Y + 0.5 - py[:, None]) ** 2) / res ** 2
    inside = h2 > 0
    z = (v[:, 2][:, None] + np.sqrt(np.where(inside, h2, 0)))[inside]
    pix = (Y * W + X)[inside]
    zbuf = np.full(pix.max() + 1, -1e9)
    np.maximum.at(zbuf, pix, z)
    g = np.broadcast_to(groups[:, None], inside.shape)[inside]
    top = (z >= zbuf[pix] - 1e-9) & (g >= 0)
    return np.bincount(g[top], minlength=groups.max() + 1)
 
 
def auto_view(xyz, radius, groups, n=600, seed=0):
    """View with the largest visible area of the highlighted residues
    (principal axes of the molecule if nothing is highlighted)."""
    if groups.max() < 0:
        w, vec = np.linalg.eigh(np.cov(xyz.T))
        return np.array([vec[:, 2], vec[:, 1], np.cross(vec[:, 2], vec[:, 1])])
 
    def score(d):
        return visible_area(xyz @ _frame(d).T, radius, groups).sum()
 
    k = np.arange(n) + 0.5                        # Fibonacci sphere of viewing directions
    phi, th = np.arccos(1 - 2 * k / n), math.pi * (1 + 5 ** 0.5) * k
    best = max(np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], key=score)
    rng, s_best = np.random.default_rng(seed), score(best)
    for spread in (0.15, 0.07, 0.03):             # local refinement
        for d in best + spread * rng.normal(size=(40, 3)):
            s = score(d)
            if s > s_best:
                best, s_best = d / np.linalg.norm(d), s
    return landscape(_frame(best), xyz)
 
 
# ----------------------------------------------------------------------------- render
def rasterize(px, py, z, radius, s, W, H):
    """Sphere z-buffer: depth (A) and index of the frontmost atom per pixel (-1 = background)."""
    zbuf = np.full((H, W), -1e9, np.float32)
    ibuf = np.full((H, W), -1, np.int32)
    z = z.astype(np.float32)
    for i in np.argsort(-(z + radius)):           # front to back, so hidden atoms are skipped early
        r = radius[i] * s
        x0, x1 = max(int(px[i] - r), 0), min(int(px[i] + r) + 2, W)
        y0, y1 = max(int(py[i] - r), 0), min(int(py[i] + r) + 2, H)
        zb = zbuf[y0:y1, x0:x1]
        if zb.size == 0 or zb.min() >= z[i] + radius[i]:
            continue
        dx = (np.arange(x0, x1) + 0.5 - px[i]) / s
        dy = (np.arange(y0, y1) + 0.5 - py[i]) / s
        h2 = (radius[i] ** 2 - dy[:, None] ** 2 - dx[None, :] ** 2).astype(np.float32)
        zz = z[i] + np.sqrt(np.maximum(h2, 0))
        m = (h2 > 0) & (zz > zb)
        zb[m] = zz[m]
        ibuf[y0:y1, x0:x1][m] = i
    return zbuf, ibuf
 
 
def outline_coverage(zbuf, ibuf, zc, part, s, width, t0, t1, part_width):
    """Line coverage (0..1) per pixel. A pixel seeds a line when a neighbouring pixel belongs
    to a sphere whose silhouette (= its centre depth) lies more than t0 A in front of it; the
    line widens from 40 % to 100 % of `width` as that gap grows from t0 to t1. Boundaries
    between different `part` codes (chains, ligand) always get a line of `part_width`."""
    zc_img = np.append(zc, -1e9).astype(np.float32)[ibuf]
    near = zc_img.copy()                          # nearest silhouette among the 4 neighbours
    np.maximum(near[1:], zc_img[:-1], out=near[1:])
    np.maximum(near[:-1], zc_img[1:], out=near[:-1])
    np.maximum(near[:, 1:], zc_img[:, :-1], out=near[:, 1:])
    np.maximum(near[:, :-1], zc_img[:, 1:], out=near[:, :-1])
    gap = near - zbuf
    del near, zc_img
    f = np.clip((gap - t0) / max(t1 - t0, 1e-6), 0, 1)
    half = np.where(gap > t0, (0.4 + 0.6 * f * f * (3 - 2 * f)) * (width * s / 2), 0).astype(np.float32)
    del gap, f
    if part_width > 0:
        c = np.append(part, -1).astype(np.int16)[ibuf]
        diff = np.zeros(c.shape, bool)
        for a, b in ((np.s_[1:], np.s_[:-1]), (np.s_[:, 1:], np.s_[:, :-1])):
            d = (c[a] != c[b]) & (c[a] >= 0) & (c[b] >= 0)
            diff[a] |= d
            diff[b] |= d
        half[diff] = np.maximum(half[diff], part_width * s / 2)
    edge = half > 0
    lab, n = ndimage.label(edge, structure=np.ones((3, 3)))     # drop specks: seed runs shorter than SPECK A
    small = np.bincount(lab.ravel(), minlength=n + 1) < SPECK * s
    small[0] = False
    half[small[lab]] = 0
    del lab
    edge = half > 0
    if not edge.any():
        return np.zeros(zbuf.shape, np.float32)
    # distance to the nearest seed pixel, and that pixel's line half-width
    dist, (iy, ix) = ndimage.distance_transform_edt(~edge, return_indices=True)
    return np.clip(half[iy, ix] + 0.5 - dist, 0, 1).astype(np.float32)
 
 
def render(v, radius, colors, part, bounds, zrange, ppa=24, ss=3, outline=0.13, edge=(0.2, 1.0),
           part_outline=0.13, fog=0.5, margin=1.5, transparent=False):
    """v: view coordinates (A), colors: N x 3 (0..255), part: int code per atom (chain / ligand),
    bounds: (xmin, xmax, ymin, ymax) of the canvas in view coordinates, zrange: depth range for the cue."""
    xmin, xmax, ymin, ymax = bounds
    w, h = (int(math.ceil((hi - lo + 2 * margin) * ppa)) for lo, hi in ((xmin, xmax), (ymin, ymax)))
    while ss > 1 and w * h * ss * ss > MAX_PIXELS:
        ss -= 1
        print(f"large canvas: supersampling reduced to {ss}")
    s, W, H = ppa * ss, w * ss, h * ss
    px, py = (v[:, 0] - xmin + margin) * s, (ymax + margin - v[:, 1]) * s
    zbuf, ibuf = rasterize(px, py, v[:, 2], radius, s, W, H)
    cov = outline_coverage(zbuf, ibuf, v[:, 2], part, s, outline, edge[0], edge[1], part_outline)
    del zbuf
    # depth cue: one flat, multiplicatively darkened colour per atom
    t = np.clip((zrange[1] - v[:, 2]) / (zrange[1] - zrange[0]), 0, 1)
    lut = colors * (1 - fog * t ** FOG_GAMMA)[:, None]
    lut = np.vstack([lut, [[255.0, 255.0, 255.0]]]).astype(np.float32)   # index -1 = background
    line = rgb(LINE).astype(np.float32)
    out = np.zeros((h, w, 4), np.float32)
    for y0 in range(0, H, ss * 64):               # composite and box-filter downsample, in bands
        ib, c = ibuf[y0:y0 + ss * 64], cov[y0:y0 + ss * 64, :, None]
        n = ib.shape[0] // ss
        pm, alpha = lut[ib] * (1 - c) + line * c, 1.0           # line over atoms / white
        if transparent:                                          # premultiplied; line over nothing
            obj = (ib >= 0)[..., None]
            pm, alpha = np.where(obj, pm, line * c), np.where(obj, 1.0, c).reshape(n, ss, w, ss).mean((1, 3))
        out[y0 // ss:y0 // ss + n, :, :3] = pm.reshape(n, ss, w, ss, 3).mean((1, 3))
        out[y0 // ss:y0 // ss + n, :, 3] = alpha
    if transparent:
        out[..., :3] /= np.maximum(out[..., 3:], 1e-6)
    out[..., 3] *= 255
    img = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))      # RGBA
    print(f"rendered {w} x {h} px, {np.unique(ibuf[ibuf >= 0]).size} of {len(v)} atoms visible")
    return img if transparent else img.convert("RGB")
 
 
# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description="Flat-colour, outlined space-filling protein pictures "
                                "(Goodsell style) with highlighted binding-site residues.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("structure", help="PDB or mmCIF file")
    p.add_argument("-o", "--out", default="render.png")
    p.add_argument("--chains", help="comma-separated chains to draw (default: all)")
    p.add_argument("--site", action="append", default=[], metavar="LIG[:CHAIN]",
                   help="highlight the residues binding this ligand (residue name; all copies, or the one in CHAIN); repeatable")
    p.add_argument("--cutoff", type=float, default=4.5, help="heavy-atom distance (A) that defines binding residues")
    p.add_argument("--site-color", default="orange", help="colour name or hex code")
    p.add_argument("--highlight", action="append", default=[], metavar="COLOR=SEL",
                   help="colour explicit residues, e.g. 'purple=A:10,12,20-25;B:5' (repeatable, later ones win)")
    p.add_argument("--ligand", nargs="?", const="teal", default=None, metavar="COLOR",
                   help="also draw the --site ligand(s), in this colour (teal if no colour is given)")
    p.add_argument("--plain", action="store_true", help="same view and canvas, but everything in the protein colour")
    p.add_argument("--protein-color", default="protein")
    p.add_argument("--view", default="auto",
                   help="'auto' (largest visible area of the highlighted residues), 3 numbers (direction from the molecule "
                        "to the viewer, file coordinates) or 9 numbers (rotation matrix, row-major); write --view=\"...\"")
    p.add_argument("--rotate", default="", help="extra rotation about the screen axes, e.g. 'y:30,x:-10' (degrees)")
    p.add_argument("--ppa", type=float, default=24, help="output pixels per Angstrom")
    p.add_argument("--ss", type=int, default=3, help="supersampling factor")
    p.add_argument("--outline", type=float, default=0.13, help="outline width (A)")
    p.add_argument("--chain-outline", type=float, default=0.13, help="width of lines between chains / around the ligand (A), 0 = off")
    p.add_argument("--edge", default="0.2,1.0", help="depth gaps (A) at which an outline starts / reaches full width")
    p.add_argument("--fog", type=float, default=0.5, help="darkening of the rearmost atoms (0 = none)")
    p.add_argument("--transparent", action="store_true", help="transparent instead of white background")
    a = p.parse_args(argv)
 
    S = Structure(a.structure)
    chains = set(a.chains.split(",")) if a.chains else set(S.chain)
    in_chain = np.isin(S.chain, list(chains))
    protein = S.polymer & in_chain
    if not protein.any():
        sys.exit(f"no polymer atoms in chains {','.join(sorted(chains))}; the file has chains {','.join(sorted(set(S.chain)))}")
 
    # base colour and highlight group of every atom
    base = np.tile(rgb(a.protein_color), (len(S.xyz), 1))
    group = np.full(len(S.xyz), -1)
    ligand = np.zeros(len(S.xyz), bool)
    for spec in a.site:
        name, _, lig_chain = spec.partition(":")
        lig = (S.resn == name) & ~S.polymer & in_chain & ((S.chain == lig_chain) if lig_chain else True)
        if not lig.any():
            sys.exit(f"ligand {spec} not found; hetero groups in the drawn chains: {', '.join(sorted(set(S.resn[~S.polymer & in_chain])))}")
        ligand |= lig
        for copy in sorted(set(S.res_id[lig]), key=res_key):       # each ligand copy is one site
            site = binding_site(S, protein, lig & (S.res_id == copy), a.cutoff)
            m = protein & np.isin(S.res_id, list(site))
            base[m], group[m] = rgb(a.site_color), group.max() + 1
            print(f"site {name} {copy}: {len(site)} residues within {a.cutoff} A: " + " ".join(sorted(site, key=res_key)))
    for spec in a.highlight:
        color, _, sel = spec.partition("=")
        m = protein & np.isin(S.res_id, list(parse_selection(sel)))
        if not m.any():
            sys.exit(f"--highlight {spec}: no residues matched")
        base[m], group[m] = rgb(color), group.max() + 1
    show_ligand = bool(a.ligand) and not a.plain
    if show_ligand:
        base[ligand] = rgb(a.ligand)
    if a.plain:
        base[:] = rgb(a.protein_color)
    colors = np.where((S.elem == "C")[:, None], base + (255 - base) * CARBON_TINT, base)
 
    # the view depends on protein and highlights only, the canvas on protein and ligand,
    # so --plain / --ligand variants of one command give superimposable pictures
    center = S.xyz[protein].mean(0)
    if a.view == "auto":
        R = auto_view(S.xyz[protein] - center, S.radius[protein], group[protein])
    else:
        num = [float(t) for t in a.view.replace(",", " ").split()]
        if len(num) == 3:
            R = landscape(_frame(num), S.xyz[protein] - center)
        elif len(num) == 9:
            R = np.array(num).reshape(3, 3)
            if not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0:
                sys.exit("--view is not a proper rotation matrix (orthonormal, det = +1)")
        else:
            sys.exit("--view takes 'auto', 3 numbers (direction) or 9 numbers (rotation matrix)")
    for step in filter(None, a.rotate.split(",")):
        axis, _, deg = step.partition(":")
        R = _rot(axis.strip().lower(), float(deg)) @ R
    view = ",".join(f"{x:.5f}" for x in R.ravel())
    print(f'--view="{view}"')
 
    v, r = (S.xyz - center) @ R.T, S.radius
    frame = protein | ligand
    bounds = ((v[frame, 0] - r[frame]).min(), (v[frame, 0] + r[frame]).max(),
              (v[frame, 1] - r[frame]).min(), (v[frame, 1] + r[frame]).max())
    zrange = (v[protein, 2].min(), v[protein, 2].max())
    draw = (protein | ligand) if show_ligand else protein
    codes = {c: i for i, c in enumerate(sorted(set(S.chain)))}
    part = np.array([codes[c] for c in S.chain]) + 1000 * ligand      # ligand is outlined against the protein
    img = render(v[draw], r[draw], colors[draw], part[draw], bounds, zrange, ppa=a.ppa, ss=a.ss,
                 outline=a.outline, edge=tuple(float(t) for t in a.edge.split(",")),
                 part_outline=a.chain_outline, fog=a.fog, transparent=a.transparent)
    meta = PngImagePlugin.PngInfo()               # keep the recipe inside the PNG
    args = [os.path.basename(t) if t in (a.structure, a.out) else t for t in (sys.argv[1:] if argv is None else argv)]
    meta.add_text("Comment", f"goodsell_render.py {' '.join(args)} | view={view}")
    img.save(a.out, **({"pnginfo": meta} if a.out.lower().endswith(".png") else {}))
    print(f"wrote {a.out}")
 
 
if __name__ == "__main__":
    main()
