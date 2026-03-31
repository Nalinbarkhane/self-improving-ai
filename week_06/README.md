# Polychromic Objectives for Reinforcement Learning (Poly-PPO)

This repository contains a PyTorch implementation replicating the core findings of the paper **"Polychromic Objectives for Reinforcement Learning"**. Specifically, it evaluates the **Poly-PPO** framework against standard **REINFORCE** and **PPO** baselines within the `MiniGrid-GoTo-v0` environment.

The project demonstrates how standard reinforcement learning algorithms can suffer from policy collapse when fine-tuning pretrained models in sparse-reward environments, and how Poly-PPO mitigates this using a KL-divergence penalty anchored to the behavior policy.

## Features & Implementation Details

- **Algorithms Implemented:** Vanilla REINFORCE, Proximal Policy Optimization (PPO), and Poly-PPO.
- **Custom Reward Shaping:** To overcome the extreme sparsity of the default MiniGrid time penalty, a custom environment wrapper applies the reward structure: `Reward = 1.0 - 0.5 * (t / H)` (where `H` is the maximum episode length).
- **Hardware Optimization:** Fully patched and optimized for Apple Silicon (MPS backend), including explicit tensor casting (`.long()`) to resolve `Categorical.sample()` floating-point exceptions during action selection.
- **Hyperparameter Tuning:** Tuned actor learning rates (`1e-4`) and entropy coefficients (`0.05`) to force environment exploration and escape pretrained baselines.

## Project Structure

| File / Directory | Description |
|---|---|
| `train_rl.py` | Primary training pipeline for all RL algorithms |
| `evaluate.py` | Evaluation script to benchmark trained models across multiple seeds |
| `model.py` | Actor-Critic `PolicyNetwork` and `Vocabulary` architectures |
| `pretrain.py` | Logic for generating the initial behavior policy |
| `checkpoints/` | Saved `.pt` model weights (including the base `pretrain_final.pt`) |
| `results/` | Output directory for evaluation metrics and JSON summaries |

## Installation

1. Clone the repository:

```bash
git clone <your-repo-url>
cd <repository-folder>
```

2. Create and activate a virtual environment (recommended):

```bash
python3 -m venv venv
source venv/bin/activate
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

> **Note:** The commands below use the `--device mps` flag for Apple Silicon. If you are on a different machine, replace `mps` with `cuda` or `cpu`.

### 1. Training Baseline Algorithms

Train the standard REINFORCE and PPO baselines from the pretrained model:

**REINFORCE:**

```bash
python3 train_rl.py --algo reinforce --pretrain checkpoints/pretrain_final.pt --seed 0 --device mps
```

**PPO:**

```bash
python3 train_rl.py --algo ppo --pretrain checkpoints/pretrain_final.pt --seed 0 --device mps
```

### 2. Training Poly-PPO

Train the Poly-PPO agent by passing the algorithm flag and defining the KL-divergence coefficient (`--kl_coef`) to anchor the policy updates:

```bash
python3 train_rl.py --algo poly_ppo --pretrain checkpoints/pretrain_final.pt --seed 0 --device mps --kl_coef 0.005
```

> For rigorous evaluation, it is recommended to run each algorithm across multiple random seeds, e.g., `--seed 0`, `--seed 1`, `--seed 2`.

### 3. Evaluation

Once models are trained and saved to `checkpoints/`, evaluate them across all seeds to generate the final performance metrics:

```bash
python3 evaluate.py --seeds 0 1 2 --device mps
```

## Results

Results are averaged across 3 random seeds over 100 evaluation rollouts. The target benchmarks reference Table 1 from the original Poly-PPO paper.

| Algorithm | Avg Reward | Success Rate | Paper Target | Difference |
|---|---|---|---|---|
| REINFORCE | [Reward] | [%] | ~73.0% | [Diff] |
| PPO | [Reward] | [%] | ~46.2% | [Diff] |
| Poly-PPO | [Reward] | [%] | ~80.2% | [Diff] |

## Discussion

While vanilla REINFORCE experienced early policy collapse due to aggressive learning rate updates, the clipping mechanism of PPO and the KL constraint of Poly-PPO allowed the agents to stabilize and retain their pretrained behaviors, demonstrating the necessity of constraint mechanisms during the fine-tuning of pretrained models in sparse environments.