#!/bin/bash
# ~minutes on a GPU: runs every generator for a few epochs to check the pipeline end to end.
#   bash scripts/smoke_test.sh            # GPU
#   DEVICE=cpu bash scripts/smoke_test.sh # CPU (slow)
set -e
cd "$(dirname "$0")/.."
DEVICE=${DEVICE:-cuda}
for G in influence_gcn crossattn_gcn gcn random; do
  python run.py configs/main.yaml --device $DEVICE --seed 1 --tag smoke_$G \
    --set generator_type=$G num_epochs=3 warmup=1 victim_epochs=1
done
python run.py configs/main.yaml --device $DEVICE --seed 1 --tag smoke_randsel \
  --set poison_select=random num_epochs=3 warmup=1 victim_epochs=1
rm -rf results/smoke_* checkpoints/crossvar/smoke_*
echo SMOKE_OK
