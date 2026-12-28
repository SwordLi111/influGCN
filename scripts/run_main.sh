#!/bin/bash
# Same 15 runs as scripts/run_main.slurm, for a machine without SLURM.
#   bash scripts/run_main.sh                 # sequential on GPU 0
#   GPUS="0 1 2 3" bash scripts/run_main.sh  # one run per GPU in parallel
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
GPUS=${GPUS:-0}
read -ra GPU_LIST <<< "$GPUS"
SETTINGS=(
  "generator_type=influence_gcn"
  "generator_type=crossattn_gcn"
  "generator_type=gcn"
  "generator_type=random"
  "generator_type=influence_gcn poison_select=random"
)
i=0
for S in "${SETTINGS[@]}"; do
  for SEED in 1 2 3; do
    GPU=${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}
    NAME=$(echo "$S" | tr ' =' '_-')_seed$SEED
    echo "[gpu $GPU] $S seed=$SEED"
    CUDA_VISIBLE_DEVICES=$GPU python run.py configs/main.yaml --seed $SEED --set $S "$@" > logs/$NAME.log 2>&1 &
    i=$((i + 1))
    if (( i % ${#GPU_LIST[@]} == 0 )); then wait; fi
  done
done
wait
python summarize.py
