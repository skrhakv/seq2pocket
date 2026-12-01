# PeSTo on LIGYSIS

We ran [PeSTo](https://www.nature.com/articles/s41467-023-37701-8) (model `i_v4_1`) on the LIGYSIS test set (2,775 chains, 6,882 pockets) using the ligand+ions scores for evaluation. We passed its per-residue predictions through the same atom-level clustering and pocket-level evaluation as seq2pocket, and compare the results with seq2pocket (GBS, ESM-2 3B, with smoothing) below.

## Results
Values are the fraction of all LIGYSIS pockets with DCC < 12 Å. RRO is the mean residue overlap over pockets hit within 12 Å.

| Method | DCC Max | DCC N+2 | DCC N | RRO |
|---|---|---|---|---|
| PeSTo (ion + ligand) | 0.676  | 0.652 | 0.600 | 0.563 |
| seq2pocket 3B, smoothing | 0.719 | 0.686 | 0.620 | 0.495 |
