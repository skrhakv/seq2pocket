#!/bin/bash
#SBATCH --partition=gpu-bio           # partition you want to run job in
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --job-name="smoothing-vis"
#SBATCH --output=/home/skrhakv/Projects/seq2pocket/data/visualizations/graphical-abstract/smoothing/candidates/logs/slurm-%j.log
#SBATCH --mail-user=vit.skrhak@matfyz.cuni.cz
#SBATCH --mail-type=END,FAIL

# Goodsell-style without / with smoothing panels for candidate CryptoBench proteins
# (few residues added by smoothing, one dominant pocket). One process per protein,
# up to $SLURM_CPUS_PER_TASK in parallel; proteins whose two panels exist are skipped.
# Submit with: sbatch src/visualizations/graphical-abstract/render-smoothing-candidates.sh

PROJECT=/home/skrhakv/Projects/seq2pocket
SCRIPT=$PROJECT/src/visualizations/graphical-abstract/smoothing-render.py
PYTHON=/work/skrhakv/miniconda3/envs/seq2pocket/bin/python
OUTDIR=$PROJECT/data/visualizations/graphical-abstract/smoothing/candidates
PROTEINS="2i3aD 5ey7B 7x0gB 3pbfA 7c63A 3vgmA 4uumA 1xgdA 1cwqA 3mwgB 8onnE 1g59A 4ttpA 5htoE 7qoqA 1k47D 1e6kA"

mkdir -p "$OUTDIR/logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one core per process

for p in $PROTEINS; do
    if [ -f "$OUTDIR/${p}_without.png" ] && [ -f "$OUTDIR/${p}_with.png" ]; then
        echo "skipping $p (already rendered)" >&2
    else
        echo "$p"
    fi
done | xargs -P "${SLURM_CPUS_PER_TASK:-4}" -I{} sh -c \
    "$PYTHON $SCRIPT {} --outdir $OUTDIR > $OUTDIR/logs/{}.log 2>&1 && echo 'done {}' || echo 'FAILED {} (see logs/{}.log)'"

echo "panels in $OUTDIR:"
ls "$OUTDIR"/*.png
