# Week 5 — Continuous Control with A2C and GAE

A2C (Advantage Actor-Critic) for continuous MuJoCo environments, comparing three advantage estimators.

## Files

| File | Purpose |
|---|---|
| `week_05.ipynb` | **Main notebook** — walks through all 6 steps |
| `networks.py` | Actor (Gaussian policy) and Critic (V(s)) networks |
| `advantage.py` | TD, Monte Carlo, and GAE advantage functions |
| `a2c_agent.py` | A2C agent with vectorized environments |
| `Gridsearch.py` | Hyperparameter grid search over 5 parameters |
| `Run_experiments.py` | Final evaluation across 3 envs × 3 methods × 3 seeds |
| `requirements.txt` | Python dependencies |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**Run experiments** (3 environments × 3 advantage methods × 3 seeds):
```bash
python Run_experiments.py --total_timesteps 1000000 --seeds 3
```

**Run grid search** (finds best hyperparameters per environment):
```bash
python Gridsearch.py --quick                          # fast test
python Gridsearch.py --total_timesteps 500000         # full search
```

**Open the notebook** for the full step-by-step walkthrough:
```bash
jupyter notebook week_05.ipynb
```

## Environments

| Environment | Obs dim | Act dim | Difficulty |
|---|---|---|---|
| `HalfCheetah-v5` | 17 | 6 | Easy |
| `Hopper-v5` | 11 | 3 | Medium |
| `Walker2d-v5` | 17 | 6 | Hard |

## Advantage Estimators

| Method | λ | Bias | Variance |
|---|---|---|---|
| 1-Step TD | 0.0 | High | Low |
| GAE | 0.95 | Balanced | Balanced |
| Monte Carlo | 1.0 | Zero | High |

All three are implemented via a single `compute_gae()` function — the λ parameter selects the method.

## Results

- `results/` — learning curves from `Run_experiments.py`
- `grid_results/` — heatmaps and sensitivity plots from `Gridsearch.py`

## Grid Search Results

Hyperparameter search over 5 parameters across 3 environments (quick grid, 8 combos per environment):

**Search space:**

| Hyperparameter | Values |
|---|---|
| `num_envs` | 4, 8 |
| `actor_lr` | 3e-4, 7e-4 |
| `critic_lr` | 5e-4, 1e-3 |
| `gamma` (γ) | 0.99 |
| `gae_lambda` (λ) | 0.95 |

**Best hyperparameters per environment:**

| Environment | num_envs | actor_lr | critic_lr | γ | λ | Score |
|---|---|---|---|---|---|---|
| HalfCheetah-v5 | 4 | 7e-4 | 5e-4 | 0.99 | 0.95 | -334.5 |
| Hopper-v5 | 4 | 7e-4 | 1e-3 | 0.99 | 0.95 | 186.4 |
| Walker2d-v5 | 4 | 7e-4 | 1e-3 | 0.99 | 0.95 | 74.0 |

**Key findings:**
- `actor_lr = 7e-4` was consistently best across all three environments
- `num_envs = 4` outperformed `num_envs = 8` in all environments — fewer parallel envs gave better sample efficiency at this timestep budget
- `critic_lr` preference varied slightly by environment (5e-4 for HalfCheetah, 1e-3 for Hopper and Walker2d)
- Sensitivity plots and pairwise heatmaps are in `grid_results/`
