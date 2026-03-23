"""
grid_search.py — Hyperparameter grid search for A2C on MuJoCo environments.

Searches over:
    1. num_envs        — Number of parallel environments
    2. actor_lr        — Policy learning rate
    3. critic_lr       — Value estimator learning rate
    4. gamma (γ)       — Discount factor
    5. gae_lambda (λ)  — GAE bias-variance tradeoff parameter

Strategy:
    - Uses GAE as the advantage estimator (since it subsumes TD and MC via λ)
    - Runs a reduced grid to keep compute manageable
    - Evaluates each combo by average return over the last 25% of training
    - Produces heatmap visualizations and a summary table

Usage:
    python grid_search.py
    python grid_search.py --total_timesteps 300000 --output_dir grid_results
    
    # For a quick test run with minimal grid:
    python grid_search.py --quick
"""

import argparse
import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from itertools import product
from a2c_agent import A2CAgent


# ═══════════════════════════════════════════════════════════════════════
# Grid Search Configuration
# ═══════════════════════════════════════════════════════════════════════

ENVIRONMENTS = [
    "HalfCheetah-v5",
    "Hopper-v5",
    "Walker2d-v5",
]

# Full search grid
FULL_GRID = {
    "num_envs":   [4, 8, 16],
    "actor_lr":   [1e-4, 3e-4, 7e-4],
    "critic_lr":  [1e-4, 5e-4, 1e-3],
    "gamma":      [0.95, 0.99, 0.999],
    "gae_lambda": [0.9, 0.95, 0.99],
}

# Quick test grid (for verification)
QUICK_GRID = {
    "num_envs":   [4, 8],
    "actor_lr":   [3e-4, 7e-4],
    "critic_lr":  [5e-4, 1e-3],
    "gamma":      [0.99],
    "gae_lambda": [0.95],
}


# ═══════════════════════════════════════════════════════════════════════
# Grid Search Execution
# ═══════════════════════════════════════════════════════════════════════

def evaluate_hparams(
    env_id: str,
    hparams: dict,
    total_timesteps: int,
    seed: int = 0,
) -> float:
    """
    Train A2C-GAE with given hyperparameters and return the 
    average return over the last 25% of training.
    """
    agent = A2CAgent(
        env_id=env_id,
        num_envs=hparams["num_envs"],
        n_steps=128,
        gamma=hparams["gamma"],
        gae_lambda=hparams["gae_lambda"],
        actor_lr=hparams["actor_lr"],
        critic_lr=hparams["critic_lr"],
        entropy_coef=0.01,
        max_grad_norm=0.5,
        advantage_type="gae",
        seed=seed,
    )

    training_log = agent.train(total_timesteps=total_timesteps, log_interval=50)
    agent.close()

    if len(training_log) == 0:
        return float("-inf")

    # Evaluate: mean return over last 25% of training
    returns = [r for _, r in training_log]
    cutoff = max(1, len(returns) * 3 // 4)
    score = np.mean(returns[cutoff:])
    return score


def run_grid_search(
    env_id: str,
    grid: dict,
    total_timesteps: int,
    output_dir: str,
) -> pd.DataFrame:
    """
    Exhaustive grid search over all hyperparameter combinations.
    """
    keys = list(grid.keys())
    values = list(grid.values())
    combos = list(product(*values))
    total_combos = len(combos)

    print(f"\n{'#'*70}")
    print(f"  GRID SEARCH: {env_id}")
    print(f"  {total_combos} combinations × {total_timesteps} timesteps each")
    print(f"{'#'*70}")

    results = []

    for i, combo in enumerate(combos):
        hparams = dict(zip(keys, combo))
        
        print(f"\n[{i+1}/{total_combos}] {hparams}")
        start_time = time.time()

        try:
            score = evaluate_hparams(
                env_id=env_id,
                hparams=hparams,
                total_timesteps=total_timesteps,
            )
        except Exception as e:
            print(f"  ERROR: {e}")
            score = float("-inf")

        elapsed = time.time() - start_time
        print(f"  Score: {score:.1f} | Time: {elapsed:.0f}s")

        results.append({
            "env_id": env_id,
            **hparams,
            "score": score,
            "time_seconds": elapsed,
        })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, f"grid_search_{env_id}.csv"), index=False)
    return df


# ═══════════════════════════════════════════════════════════════════════
# Visualization
# ═══════════════════════════════════════════════════════════════════════

def plot_grid_results(all_results: pd.DataFrame, output_dir: str):
    """
    Create visualization of grid search results.
    
    Generates:
    1. Per-environment heatmaps for the top 2 most impactful hyperparameter pairs
    2. Summary bar chart of best vs worst configurations
    """
    hparam_cols = ["num_envs", "actor_lr", "critic_lr", "gamma", "gae_lambda"]

    for env_id in ENVIRONMENTS:
        env_df = all_results[all_results["env_id"] == env_id].copy()
        if env_df.empty:
            continue

        # ── Marginal analysis: average score for each value of each hparam ──
        fig, axes = plt.subplots(1, 5, figsize=(22, 4))
        fig.suptitle(
            f"Hyperparameter Sensitivity — {env_id}",
            fontsize=14, fontweight="bold",
        )

        for ax, col in zip(axes, hparam_cols):
            grouped = env_df.groupby(col)["score"].agg(["mean", "std"]).reset_index()
            grouped = grouped.sort_values(col)

            x_labels = [f"{v:.0e}" if isinstance(v, float) and v < 0.01
                        else str(v) for v in grouped[col]]

            ax.bar(
                range(len(grouped)),
                grouped["mean"],
                yerr=grouped["std"],
                capsize=4,
                color="#2A9D8F",
                alpha=0.8,
                edgecolor="white",
            )
            ax.set_xticks(range(len(grouped)))
            ax.set_xticklabels(x_labels, fontsize=8, rotation=30)
            ax.set_title(col, fontsize=11, fontweight="bold")
            ax.set_ylabel("Avg Score" if col == hparam_cols[0] else "")
            ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, f"sensitivity_{env_id}.png"),
            dpi=150, bbox_inches="tight",
        )
        plt.close()

    # ── Summary: best configuration per environment ──
    summary_rows = []
    for env_id in ENVIRONMENTS:
        env_df = all_results[all_results["env_id"] == env_id]
        if env_df.empty:
            continue
        best_row = env_df.loc[env_df["score"].idxmax()]
        summary_rows.append(best_row)

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(
            os.path.join(output_dir, "best_hyperparameters.csv"), index=False
        )
        print("\n" + "=" * 70)
        print("BEST HYPERPARAMETERS PER ENVIRONMENT")
        print("=" * 70)
        for _, row in summary_df.iterrows():
            print(f"\n{row['env_id']}:")
            print(f"  num_envs:   {int(row['num_envs'])}")
            print(f"  actor_lr:   {row['actor_lr']}")
            print(f"  critic_lr:  {row['critic_lr']}")
            print(f"  gamma:      {row['gamma']}")
            print(f"  gae_lambda: {row['gae_lambda']}")
            print(f"  Score:      {row['score']:.1f}")


def plot_heatmaps(all_results: pd.DataFrame, output_dir: str):
    """
    Create pairwise heatmaps for the two most impactful hyperparameter pairs.
    Shows how pairs of hyperparameters interact.
    """
    pairs = [
        ("actor_lr", "critic_lr"),
        ("gamma", "gae_lambda"),
        ("num_envs", "actor_lr"),
    ]

    for env_id in ENVIRONMENTS:
        env_df = all_results[all_results["env_id"] == env_id]
        if env_df.empty:
            continue

        fig, axes = plt.subplots(1, len(pairs), figsize=(6 * len(pairs), 5))
        if len(pairs) == 1:
            axes = [axes]

        fig.suptitle(
            f"Pairwise Heatmaps — {env_id}", fontsize=14, fontweight="bold"
        )

        for ax, (p1, p2) in zip(axes, pairs):
            pivot = env_df.groupby([p1, p2])["score"].mean().reset_index()
            pivot_table = pivot.pivot(index=p1, columns=p2, values="score")

            if pivot_table.empty or pivot_table.shape[0] < 2:
                ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center")
                continue

            im = ax.imshow(
                pivot_table.values, cmap="YlGn", aspect="auto",
                interpolation="nearest",
            )
            ax.set_xticks(range(len(pivot_table.columns)))
            ax.set_yticks(range(len(pivot_table.index)))

            fmt = lambda v: f"{v:.0e}" if isinstance(v, float) and v < 0.01 else f"{v}"
            ax.set_xticklabels([fmt(v) for v in pivot_table.columns], fontsize=8, rotation=30)
            ax.set_yticklabels([fmt(v) for v in pivot_table.index], fontsize=8)
            ax.set_xlabel(p2, fontsize=10)
            ax.set_ylabel(p1, fontsize=10)

            # Add value annotations
            for i in range(pivot_table.shape[0]):
                for j in range(pivot_table.shape[1]):
                    val = pivot_table.values[i, j]
                    if not np.isnan(val):
                        ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                                fontsize=7, color="black" if val > pivot_table.values.mean() else "white")

            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.savefig(
            os.path.join(output_dir, f"heatmaps_{env_id}.png"),
            dpi=150, bbox_inches="tight",
        )
        plt.close()


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A2C Hyperparameter Grid Search")
    parser.add_argument("--total_timesteps", type=int, default=500_000,
                        help="Timesteps per grid search evaluation")
    parser.add_argument("--output_dir", type=str, default="grid_results",
                        help="Output directory")
    parser.add_argument("--quick", action="store_true",
                        help="Use reduced grid for quick testing")
    args = parser.parse_args()

    grid = QUICK_GRID if args.quick else FULL_GRID
    total_combos = 1
    for v in grid.values():
        total_combos *= len(v)
    print(f"Grid size: {total_combos} combinations per environment")
    print(f"Total runs: {total_combos * len(ENVIRONMENTS)}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Save grid configuration
    with open(os.path.join(args.output_dir, "grid_config.json"), "w") as f:
        json.dump({"grid": {k: [str(v) for v in vals] for k, vals in grid.items()},
                    "total_timesteps": args.total_timesteps}, f, indent=2)

    # Run grid search for each environment
    all_dfs = []
    for env_id in ENVIRONMENTS:
        df = run_grid_search(
            env_id=env_id,
            grid=grid,
            total_timesteps=args.total_timesteps,
            output_dir=args.output_dir,
        )
        all_dfs.append(df)

    all_results = pd.concat(all_dfs, ignore_index=True)
    all_results.to_csv(
        os.path.join(args.output_dir, "all_grid_results.csv"), index=False
    )

    # Generate visualizations
    plot_grid_results(all_results, args.output_dir)
    plot_heatmaps(all_results, args.output_dir)

    print("\nGrid search complete! Check output directory for results.")