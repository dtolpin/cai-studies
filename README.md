# MDP planning as policy inference: studies

* algorithm - `vsmc/`
* domains - `domain/`
* baselines - `baselines/`
* experiment scripts - `scripts/`
* Plots and tables - `scripts/plots.jl` (Julia Pluto.jl notebook)

## Installation and execution

Policy VSMC is in Go. 

1. Install Go 1.25 or newer.
2. Run `make`.
3. For individual domain instances, execute 
 * Grid world: `./gw domain/gridworld/instances/3.json` (or another instance).
 * Blackjack: `./bj`
 * Tireworld: `./tw domain/tireworld/instances/1.json` (or another instance).
 * Academic Advising: `./aa domain/advising/1.json` (or another instance).
4. For full experiments:
  * `scripts/gw` --- Gridworld
  * `scripts/gw-no-deterministic-policy`, `scripts/gw-no-shared-dynamics` --- Gridworld ablation studies
  * `scripts/bj` --- Blackjack
  * `scripts/tw` --- Tireworld
  * `scripts/aa` --- Academic Advising

Baselines are in Python, based on CleanRL SAC code, adapted to discrete domains.

1. Install Python 3.11 or newer.
2. Run `pip install -r baselines/requirements.txt`.
3. Scripts for baselines:
  * `scripts/gw-sac` --- Gridworld.
  * `scripts/bj-sac` --- Blackjack.
  * `scripts/tw-sac` --- Tireworld.
  * `scripts/aa-sac` --- Academic Advising.

## Python Translation (Poetry)

The repository now includes a Python package that:
1. Packages baseline code under `src/gocai_baselines`.
2. Ports core Go modules under `src/gocai` (SMC, trace/model reduction, and domain simulators).

Setup:
1. Install Poetry.
2. Run `poetry install`.

Examples:
* `poetry run gocai-sac --env-id GridWorld-3-v0`
* `poetry run gocai-eval-sac --model-path runs/.../sac.cleanrl_model`
* `poetry run gocai-savegw instance.json`
* `poetry run gocai-gw domain/gridworld/instances/3.json --niter 400 --nparticles 32 --mparticles 1000`

## Visualization

Visualization notebook is in Julia. 

1. Install Julia.
2. Install Pluto.jl in Julia.
3. Put evaluation result files in `results/`.
3. Open notebook `scripts/plots.jl`.
