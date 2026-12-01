# Multi-chain pocket evaluation

Seq2Pocket now clusters the predicted residues of all chains of a structure together, so a pocket can span several chains. We evaluated this updated pipeline on the CryptoBench test set: on the single-chain subset used in the publication, and on the whole test set including multi-chain pockets.

| Metric (DCC < 12 Å) | Single-chain: official publication | Single + multi-chain: new |
|---|---|---|
| DCC<sub>N</sub>   | 0.7042 | 0.6466 |
| DCC<sub>N+2</sub> | 0.7559 | 0.7406 |
| DCC<sub>MAX</sub> | 0.7606 | 0.7519 |
| RRO (mean)        | 0.5180 | 0.5254 |
| Pockets           | 213    | 266    |

RRO is computed for the pockets matched within DCC ≤ 12 Å. The publication evaluated single-chain pockets only.

## What changed

- **Clustering over all predicted chains.** Previously, each chain was predicted and clustered separately, so a pocket could never span chains. Now each chain is still predicted and smoothed separately, but then the predicted residues of all chains are clustered together.
- **Evaluation on the evaluated chains only.** Only the chains with annotated pockets from CryptoBench test set are predicted and clustered in this evaluation: the annotated chain for single-chain entries, and the `apo_chain` chains for multi-chain entries. Running on all chains of a structure would skew the evaluation. The model can find valid binding sites on chains that are not annotated, and these would count as wrong predictions and push the annotated pockets out of the top-ranked ones (DCC<sub>N</sub> and DCC<sub>N+2</sub> metrics). With all chains included, single-chain DCC<sub>N</sub> would have dropped to about 0.46.

Run with `sbatch run-sbatch.sh` (script: `engine_evaluation.py`, log: `logs/`).
