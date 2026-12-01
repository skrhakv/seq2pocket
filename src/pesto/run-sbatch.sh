#!/bin/bash
#SBATCH --partition=gpu-bio           # partition you want to run job in
#SBATCH --time=48:00:00           # walltime for the job in format (days-)hours:minutes:seconds
#SBATCH --nodes=1                 # number of nodes (can be only 1)
#SBATCH --mem=128000               # memory resource per node
#SBATCH --job-name="pesto-ligysis"     # change to your job name
#SBATCH --output=/home/skrhakv/Projects/seq2pocket/src/pesto/logs/pesto-%j.log       # stdout and stderr output file
#SBATCH --mail-user=vit.skrhak@matfyz.cuni.cz
#SBATCH --mail-type=END,FAIL

# Requires the PeSTo repository cloned at /work/skrhakv/PeSTo
# (git clone https://github.com/LBM-EPFL/PeSTo.git); no extra packages needed in cryptic-nn.

set -e  # stop at the first failing step

# conda is not on PATH in the batch shell, so load it explicitly
source /work/skrhakv/miniconda3/etc/profile.d/conda.sh
conda activate cryptic-nn

cd /home/skrhakv/Projects/seq2pocket

echo "=== PeSTo inference on LIGYSIS ==="
# writes data/predictions/pesto/{pdb_id}{chain_id}.npy; already existing files are skipped, so with
# all predictions in place this step takes seconds and the job only runs the evaluation
# (add --overwrite to recompute all chains)
python3 src/pesto/run_pesto_predictions.py

echo "=== Pocket-level evaluation ==="
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 \
    src/pesto/atom-pocket-level-evaluation-pesto.ipynb
