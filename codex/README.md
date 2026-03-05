# MDP Planning as Policy Inference (JAX)

JAX implementation of Bayesian policy inference with a deterministic-policy VSMC sweep, plus Gridworld case studies from `paper.tex`.

## Quick Start (Gridworld)

### 1) Install

```bash
poetry install
```

Python requirement: `>=3.11,<3.14`.

### 2) Run all Gridworld case studies

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl \
poetry run python run_gridworld_case_studies.py \
  --output-dir outputs \
  --seed 0
```

Outputs:

- `outputs/gridworld_case_studies.json`
- `outputs/policy_maps/*.png`

### 3) Run the logged multimodal training job

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl \
poetry run python -m mppi.multimodal_logged_run \
  --output-dir outputs/multimodal_long_run \
  --iterations 10000 \
  --eval-every 100 \
  --eval-rollouts 1000 \
  --num-particles 10 \
  --learning-rate 1e-4 \
  --mean-log-window 100 \
  --warmup-iters 1000
```

Outputs:

- `multimodal_training_log.csv` (expected return, mean_log_z_hat, policy variation metrics)
- `policy_maps/multimodal_policy_latest.png` (overwritten each eval)
- `policy_maps/multimodal_policy_final.png`
- `multimodal_final_metrics.json`

If `--seed` is omitted, a random seed is used.

## Implemented Gridworld Instances

Internal coordinates are zero-based `(row, col)`. User/paper coordinates are one-based.

- Common settings:
  - Grid size: `4x4`
  - Start: `(1,1)` -> `(0,0)`
  - Goal: `(4,4)` -> `(3,3)`
  - Horizon: `20`
  - `p_succ = 0.8`
  - Action cost: `-0.1`
  - Goal reward: `+5`
  - Red-cell reward: `-1`

- `multimodal` red cells:
  - `(2,2)-(3,3)` -> `(1,1), (1,2), (2,1), (2,2)`

- `unimodal` red cells (corner pattern):
  - `(3,1), (4,1), (4,2), (1,3), (1,4), (2,4)`
  - zero-based: `(2,0), (3,0), (3,1), (0,2), (0,3), (1,3)`

- `flat`:
  - no red/swamp penalties (only action cost + goal reward)

## Notes on Visualization

- Policy maps are rendered in bottom-left-origin orientation for consistency with the paper figures.
- Cross ray order is action order `(Right, Up, Left, Down)`.
- Cell color indicates reward type only; state features used by the policy network are normalized `(x, y)` coordinates.

## Where to Look in Code

- Sweep/objective: `mppi/policy_vsmc.py`
- Gridworld domain: `mppi/gridworld.py`
- Case study definitions: `mppi/case_studies.py`
- Logged multimodal run: `mppi/multimodal_logged_run.py`
