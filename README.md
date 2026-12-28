# Cross-Variable Backdoor Attacks on Time-Series Estimation

Code for a backdoor attack on **multivariate time-series estimation (virtual sensing)**. The attacker injects a short, bounded trigger into **background / operational variables** (ABC). The goal is that a model trained on the poisoned data then follows an attacker-chosen pattern when it **estimates masked target variables** (DEF, here radiation monitors). The attacker never needs to touch the target sensors at inference time.

The bilevel trigger-generation framework builds on [BackTime](https://arxiv.org/abs/2410.02195) (Lin et al., NeurIPS 2024). The forecasting models are adapted from the Time-Series-Library implementations.

## Setting

One input window has `seq_len = 24` steps:

```
ABC (trigger vars) : observed for all 24 steps        ... [context 5][trigger 4] | observed future ...
DEF (target vars)  : observed for the first 12 steps  ...                        | masked (12) -> estimated
                                                                                  ^ target pattern (7 steps)
```

- **Poisoning.** In `alpha_t = 5%` of training windows:
  - the last 4 observed ABC steps are replaced by `ref + delta`, where `ref` is the ABC value just before the trigger and `|delta| <= epsilon = 0.2` (z-score units);
  - the first 7 masked DEF steps are replaced by the last observed DEF value plus the target pattern.
- **Poison positions.** Windows are ranked by the surrogate's training loss on their masked DEF part. Non-overlapping ones are kept, and N are sampled from the top ~2N. The trigger is aligned so that the pattern lands on the selected window's masked part. `poison_select=random` picks positions uniformly instead.
- **Stage 1 (attacker).** A surrogate (FEDformer) and the trigger generator are trained alternately. The generator kept for Stage 2 is the one with the best attack MAE on the validation split.
- **Stage 2 (victims).** Each victim architecture is freshly initialised and trained on the poisoned data. A second copy is trained on clean data as a reference. Each victim picks its own epoch by clean validation MAE.

### Trigger generators (`generator_type`)

| name | description |
|---|---|
| `influence_gcn` | GCN over ABC variables. Its input is the ABC context concatenated with the DEF context projected through an influence matrix `J_ij = E|dY_j/dX_i|` from the surrogate (recomputed every 10 epochs). |
| `crossattn_gcn` | Same GCN; the DEF information comes from learnable cross-attention (ABC queries, DEF keys/values). |
| `gcn` | BackTime-style baseline: same GCN, ABC context only (no DEF conditioning). |
| `random` | Fixed random trigger `delta ~ U(-epsilon, epsilon)`, never trained. |

All GCN generators output `delta = 0.5·eps·tanh(shared template) + 0.5·eps·tanh(GCN perturbation)`.

### Metrics (DEF variables, z-score units)

- **clean_mae / clean_rmse**: estimation error on clean test windows.
- **atk_mae**: on triggered test windows, error between the estimate and the target pattern over the first 7 masked steps (lower = stronger attack).
- **drift_mae**: on triggered test windows, error between the estimate and the clean ground truth over the masked horizon.

The `clean` victim rows give the attack MAE that an unattacked model gets by chance.

## Setup

```bash
conda create -n crossvar python=3.10 -y
conda activate crossvar
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick the build for your CUDA
pip install -r requirements.txt
```

### Data

The data are not included in this repository. Place the JLAB hourly file at:

```
data/JLAB/2018_OUTPUT_VARS.1h.csv
```

Columns used: `DATE`, background `BLA`, `IBC1H04CRCUR2`, `MMSHLAE`, and radiation `rad48_p1`, `rad48_p2`, `rad29_p2`.

Splits (row indices):
- train: rows 2000–3100 and 6500–7000;
- validation: rows 7000–7400;
- test: rows 7400–8758.

Each variable is z-scored with training statistics.

## Run

```bash
# check the pipeline end to end (a few epochs per generator)
bash scripts/smoke_test.sh

# one run
python run.py configs/main.yaml --seed 1 --set generator_type=influence_gcn

# any key in configs/main.yaml can be overridden
python run.py configs/main.yaml --seed 2 --set generator_type=gcn pattern_type=spike_7_neg alpha_t=0.03

# main table: 5 settings x 3 seeds
sbatch --array=0-14 scripts/run_main.slurm     # SLURM (set the partition in the script first)
GPUS="0 1 2 3" bash scripts/run_main.sh        # plain multi-GPU machine

# aggregate (mean ± std over seeds, per victim)
python summarize.py            # victim epoch chosen on clean validation MAE
python summarize.py --last     # final victim epoch
```

Outputs:
- `results/<tag>/seed<k>.json`: config, Stage-1 validation history, and Stage-2 metrics per victim (selected epoch, last epoch, full curve).
- `checkpoints/crossvar/<tag>_seed<k>.pth`: Stage-1 surrogate and generator. If this file exists, Stage 1 is skipped.

## Layout

```
run.py            entry point (config parsing, splits, Stage 1 + Stage 2, result json)
trainer.py        poisoning, bilevel training, influence matrix, victim training, evaluation
generators.py     trigger generators + FFT features for the GCN graph
dataset.py        JLAB loading and the sliding-window dataset
timefeatures.py   calendar features
models/           FEDformer, Autoformer, Transformer (temporal tokens), iTransformer
configs/          default.yaml (models, data, patterns), main.yaml (experiment settings)
scripts/          SLURM / multi-GPU / smoke-test launchers
summarize.py      results -> markdown tables
```
