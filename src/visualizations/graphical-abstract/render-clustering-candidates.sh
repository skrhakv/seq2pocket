#!/bin/bash
#SBATCH --partition=gpu-bio           # partition you want to run job in (no GPU requested)
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --job-name="clustering-vis"
#SBATCH --output=/home/skrhakv/Projects/seq2pocket/data/visualizations/graphical-abstract/clustering/panels/logs/slurm-%j.log
#SBATCH --mail-user=vit.skrhak@matfyz.cuni.cz
#SBATCH --mail-type=END,FAIL

# Goodsell-style predicted / DBSCAN / seq2pocket panels (transparent background) for candidate
# CryptoBench proteins where DBSCAN and seq2pocket cluster the smoothed prediction differently
# (picked from clustering/summary.csv). One process per protein, up to $SLURM_CPUS_PER_TASK in
# parallel; proteins whose three panels exist are skipped.
# Submit with: sbatch src/visualizations/graphical-abstract/render-clustering-candidates.sh
# (other proteins: sbatch ... render-clustering-candidates.sh 1abcA 2defB)

PROJECT=/home/skrhakv/Projects/seq2pocket
SCRIPT=$PROJECT/src/visualizations/graphical-abstract/clustering-render.py
PYTHON=/work/skrhakv/miniconda3/envs/seq2pocket/bin/python
OUTDIR=$PROJECT/data/visualizations/graphical-abstract/clustering/panels
PROTEINS="${*:-2i3aD 5ey7B 3h8aB 1evyA 3vgmA 7x0gB 4bg8A 6kscA 7yjcA 7qoqA 8breB 1xgdA 5locA 1bzjA 2d05A}"

mkdir -p "$OUTDIR/logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one core per process

for p in $PROTEINS; do
    if [ -f "$OUTDIR/${p}_predicted.png" ] && [ -f "$OUTDIR/${p}_dbscan.png" ] && [ -f "$OUTDIR/${p}_seq2pocket.png" ]; then
        echo "skipping $p (already rendered)" >&2
    else
        echo "$p"
    fi
done | xargs -P "${SLURM_CPUS_PER_TASK:-4}" -I{} sh -c \
    "$PYTHON $SCRIPT {} --outdir $OUTDIR > $OUTDIR/logs/{}.log 2>&1 && echo 'done {}' || echo 'FAILED {} (see logs/{}.log)'"

echo "panels in $OUTDIR:"
ls "$OUTDIR"/*.png
