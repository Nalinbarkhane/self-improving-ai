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

*Note: Results are averaged across 3 random seeds over 100 evaluation rollouts. The target benchmarks reference Table 1 from the original Poly-PPO paper.*

| Algorithm | Avg Reward | Success Rate | Paper Target | Difference |
| :--- | :--- | :--- | :--- | :--- |
| **REINFORCE** | 0.1276 ± 0.0008 | 15.52% ± 0.18% | ~73.0% | -57.48% |
| **PPO** | 0.1001 ± 0.0013 | 11.70% ± 0.11% | ~46.2% | -34.50% |
| **Poly-PPO** | 0.1138 ± 0.0060 | 14.03% ± 0.69% | ~80.2% | -66.17% |

### Discussion & Analysis
During this replication study, the agents successfully demonstrated early learning (peaking at ~25% success rates during initial smoke tests), but ultimately suffered from severe policy collapse over the 1-million-step training horizon. 

**Diagnostic Breakdown:**
1. **The Pretraining Trap:** The default MiniGrid reward sparsity made it extremely difficult for the algorithms to escape the pretrained behavioral policy. 
2. **Hyperparameter Sensitivity:** To force exploration, the actor learning rate was increased to `1e-4` and the entropy coefficient to `0.05`. While this successfully unblocked early exploration, the aggressive updates proved too volatile for a 1-million-step run.
3. **Catastrophic Forgetting:** Despite the constraint mechanisms of PPO (gradient clipping) and Poly-PPO (KL-divergence anchoring), the models eventually over-optimized for sub-optimal paths and forgot their pretrained behaviors, converging back to a 11-15% success rate. 

These findings strongly highlight the extreme fragility of standard reinforcement learning algorithms and the extreme hyperparameter sensitivity required to perfectly replicate published RL benchmarks in sparse-reward environments.