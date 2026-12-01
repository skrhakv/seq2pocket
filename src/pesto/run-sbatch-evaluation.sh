#!/bin/bash
#SBATCH --partition=gpu-bio           # partition you want to run job in
#SBATCH --time=12:00:00           # walltime for the job in format (days-)hours:minutes:seconds
#SBATCH --nodes=1                 # number of nodes (can be only 1)
#SBATCH --mem=64000               # memory resource per node
#SBATCH --job-name="pesto-ligysis-eval"     # change to your job name
#SBATCH --output=/home/skrhakv/Projects/seq2pocket/src/pesto/logs/pesto-eval-%j.log       # stdout and stderr output file
#SBATCH --mail-user=vit.skrhak@matfyz.cuni.cz
#SBATCH --mail-type=END,FAIL

# Evaluation only: expects PeSTo predictions in data/predictions/pesto (see run-sbatch.sh).
# Executes the whole notebook, i.e. all PeSTo score variants (~1 h each).

set -e  # stop at the first failing step

# conda is not on PATH in the batch shell, so load it explicitly
source /work/skrhakv/miniconda3/etc/profile.d/conda.sh
conda activate cryptic-nn

cd /home/skrhakv/Projects/seq2pocket

echo "=== Pocket-level evaluation ==="
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 \
    src/clustering/atom-pocket-level-evaluation-pesto.ipynb
