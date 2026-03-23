"""
run_experiments.py — Run A2C with three advantage estimators on three MuJoCo environments.

This script:
    1. Trains A2C-TD, A2C-MC, A2C-GAE on HalfCheetah-v5, Hopper-v5, Walker2d-v5
    2. Runs 3 seeds per combination for statistical reliability
    3. Produces one learning curve plot per environment (3 curves per plot)
    4. Saves all results to CSV for further analysis

Usage:
    python run_experiments.py
    python run_experiments.py --total_timesteps 500000 --seeds 3
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product

from a2c_agent import A2CAgent


# ═══════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════

ENVIRONMENTS = [
    "HalfCheetah-v5",  # 17-dim obs, 6-dim action — locomotion on flat ground
    "Hopper-v5",       # 11-dim obs, 3-dim action — single-leg hopping
    "Walker2d-v5",     # 17-dim obs, 6-dim action — bipedal walking
]

ADVANTAGE_TYPES = {
    "td":  "A2C (1-Step TD)",
    "mc":  "A2C (Monte Carlo)",
    "gae": "A2C (GAE)",
}

# Default hyperparameters (reasonable for MuJoCo continuous control)
DEFAULT_HPARAMS = {
    "num_envs":    8,
    "n_steps":     128,       # Steps per rollout before update
    "gamma":       0.99,
    "gae_lambda":  0.95,      # Only used by GAE
    "actor_lr":    3e-4,
    "critic_lr":   1e-3,
    "entropy_coef": 0.01,
    "max_grad_norm": 0.5,
}


# ═══════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════

def run_single_experiment(
    env_id: str,
    advantage_type: str,
    total_timesteps: int,
    seed: int,
    hparams: dict = None,
) -> list:
    """Train one A2C agent and return the training log."""
    hp = {**DEFAULT_HPARAMS, **(hparams or {})}
    
    print(f"\n{'='*70}")
    print(f"  ENV: {env_id} | METHOD: {ADVANTAGE_TYPES[advantage_type]} | SEED: {seed}")
    print(f"{'='*70}")

    agent = A2CAgent(
        env_id=env_id,
        num_envs=hp["num_envs"],
        n_steps=hp["n_steps"],
        gamma=hp["gamma"],
        gae_lambda=hp["gae_lambda"],
        actor_lr=hp["actor_lr"],
        critic_lr=hp["critic_lr"],
        entropy_coef=hp["entropy_coef"],
        max_grad_norm=hp["max_grad_norm"],
        advantage_type=advantage_type,
        seed=seed,
    )

    training_log = agent.train(total_timesteps=total_timesteps, log_interval=25)
    agent.close()

    return training_log


def run_all_experiments(total_timesteps: int, num_seeds: int, output_dir: str):
    """
    Run all (environment × advantage_type × seed) combinations.
    
    Returns a DataFrame with columns:
        [env_id, advantage_type, seed, timestep, mean_return]
    """
    os.makedirs(output_dir, exist_ok=True)
    all_results = []

    for env_id in ENVIRONMENTS:
        for adv_type in ADVANTAGE_TYPES:
            for seed in range(num_seeds):
                log = run_single_experiment(
                    env_id=env_id,
                    advantage_type=adv_type,
                    total_timesteps=total_timesteps,
                    seed=seed,
                )
                for timestep, mean_return in log:
                    all_results.append({
                        "env_id": env_id,
                        "advantage_type": adv_type,
                        "advantage_label": ADVANTAGE_TYPES[adv_type],
                        "seed": seed,
                        "timestep": timestep,
                        "mean_return": mean_return,
                    })

    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(output_dir, "experiment_results.csv"), index=False)
    print(f"\nResults saved to {output_dir}/experiment_results.csv")
    return df


# ═══════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════

def smooth(values, window=20):
    """Simple moving average for smoother learning curves."""
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_learning_curves(df: pd.DataFrame, output_dir: str):
    """
    For each environment, plot the learning curves of all three A2C variants
    in a single chart. Shows mean ± std across seeds.
    """
    colors = {
        "td":  "#E63946",   # Red
        "mc":  "#457B9D",   # Blue
        "gae": "#2A9D8F",   # Teal
    }

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        "A2C Learning Curves: 1-Step TD vs Monte Carlo vs GAE",
        fontsize=15, fontweight="bold", y=1.02,
    )

    for ax, env_id in zip(axes, ENVIRONMENTS):
        env_df = df[df["env_id"] == env_id]

        for adv_type, label in ADVANTAGE_TYPES.items():
            adv_df = env_df[env_df["advantage_type"] == adv_type]

            if adv_df.empty:
                continue

            # Group by timestep across seeds, compute mean and std
            grouped = adv_df.groupby("timestep")["mean_return"]
            mean = grouped.mean()
            std = grouped.std().fillna(0)

            timesteps = mean.index.values
            mean_vals = mean.values
            std_vals = std.values

            # Smooth for cleaner visualization
            if len(mean_vals) > 20:
                window = 20
                mean_smooth = smooth(mean_vals, window)
                std_smooth = smooth(std_vals, window)
                t_smooth = timesteps[window - 1:][:len(mean_smooth)]
            else:
                mean_smooth = mean_vals
                std_smooth = std_vals
                t_smooth = timesteps

            ax.plot(t_smooth, mean_smooth, label=label, color=colors[adv_type], linewidth=2)
            ax.fill_between(
                t_smooth,
                mean_smooth - std_smooth,
                mean_smooth + std_smooth,
                alpha=0.15,
                color=colors[adv_type],
            )

        ax.set_title(env_id, fontsize=13, fontweight="bold")
        ax.set_xlabel("Timesteps", fontsize=11)
        ax.set_ylabel("Mean Episodic Return", fontsize=11)
        ax.legend(fontsize=9, loc="lower right")
        ax.grid(True, alpha=0.3)
        ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "learning_curves.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Learning curves saved to {plot_path}")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A2C Continuous Control Experiments")
    parser.add_argument("--total_timesteps", type=int, default=1_000_000,
                        help="Total timesteps per experiment")
    parser.add_argument("--seeds", type=int, default=3,
                        help="Number of random seeds per experiment")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Directory for results and plots")
    args = parser.parse_args()

    # Run all experiments
    df = run_all_experiments(
        total_timesteps=args.total_timesteps,
        num_seeds=args.seeds,
        output_dir=args.output_dir,
    )

    # Generate plots
    plot_learning_curves(df, output_dir=args.output_dir)
    print("\nAll experiments complete!")