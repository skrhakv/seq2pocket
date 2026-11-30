#!/bin/bash
# DBSCAN clusters of the smoothed CryptoBench predictions (CPU only, no GPU requested).
# Submit from anywhere:  sbatch src/visualizations/graphical-abstract/clustering-compute.sbatch
#SBATCH --partition=gpu-bio
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --job-name="dbscan-clusters"
#SBATCH --output=/home/skrhakv/Projects/seq2pocket/data/visualizations/graphical-abstract/clustering/clustering-compute-%j.log
#SBATCH --mail-user=vit.skrhak@matfyz.cuni.cz
#SBATCH --mail-type=END,FAIL

set -euo pipefail
cd /home/skrhakv/Projects/seq2pocket/src/visualizations/graphical-abstract
/work/skrhakv/miniconda3/envs/cryptic-nn/bin/python clustering-compute.py "$@"
