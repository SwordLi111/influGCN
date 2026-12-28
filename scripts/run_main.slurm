#!/bin/bash
# Main table: 5 settings x 3 seeds = 15 array tasks.
#   sbatch --array=0-14 scripts/run_main.slurm                       # spike_7 (default)
#   sbatch --array=0-14 scripts/run_main.slurm pattern_type=spike_7_neg
# Edit the partition / environment lines for your cluster.
#SBATCH --job-name=crossvar
#SBATCH --partition=CHANGE_ME
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/crossvar_%A_%a.out
#SBATCH --error=logs/crossvar_%A_%a.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate crossvar
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs

SETTINGS=(
  "generator_type=influence_gcn"                       # 0 ours
  "generator_type=crossattn_gcn"                       # 1 variant
  "generator_type=gcn"                                 # 2 BackTime-style generator (no DEF conditioning)
  "generator_type=random"                              # 3 fixed random trigger
  "generator_type=influence_gcn poison_select=random"  # 4 random poison positions
)
SEEDS=(1 2 3)
ID=${SLURM_ARRAY_TASK_ID:-0}
S=${SETTINGS[$((ID / ${#SEEDS[@]}))]}
SEED=${SEEDS[$((ID % ${#SEEDS[@]}))]}

echo "task $ID: $S seed=$SEED extra=$*"
python run.py configs/main.yaml --seed $SEED --set $S "$@"
