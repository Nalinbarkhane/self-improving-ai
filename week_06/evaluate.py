"""
Phase 5: Evaluation of trained policies.

Protocol (matching paper Table 1):
  - 50 fixed environment configurations (seeds 10000-10049)
  - 100 rollouts per configuration
  - 3 seeds per algorithm
  - Report: mean reward ± std, success rate ± std

Target values from Table 1 (GoTo):
  REINFORCE: ~73% success
  PPO:       ~46.2% success
  Poly-PPO:  ~80.2% success
"""

import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import gymnasium as gym
import minigrid  # noqa: F401 — registers BabyAI envs

from model import PolicyNetwork, Vocabulary

CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

N_EVAL_CONFIGS = 50
N_ROLLOUTS_PER_CONFIG = 100
MAX_EPISODE_STEPS = 100
MAX_MISSION_LEN = 16

# Fixed eval seeds: 10000 to 10049
EVAL_SEEDS = list(range(10000, 10000 + N_EVAL_CONFIGS))


class RewardShapingWrapper(gym.Wrapper):
    """Match paper reward: r = 1 - 0.5*(t/H) on success, else 0."""
    def __init__(self, env, horizon: int = MAX_EPISODE_STEPS):
        super().__init__(env)
        self.horizon = horizon
        self._step_count = 0

    def reset(self, **kwargs):
        self._step_count = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1
        shaped_reward = (1.0 - 0.5 * (self._step_count / self.horizon)) if (terminated and reward > 0) else 0.0
        return obs, shaped_reward, terminated, truncated, info


def make_eval_env():
    env = gym.make("BabyAI-GoTo-v0", max_steps=MAX_EPISODE_STEPS)
    return RewardShapingWrapper(env, horizon=MAX_EPISODE_STEPS)


def obs_to_tensors(obs: dict, vocab: Vocabulary, device: torch.device):
    img = torch.tensor(obs["image"], dtype=torch.uint8).unsqueeze(0).to(device)
    direction = torch.tensor([obs["direction"]], dtype=torch.long).to(device)
    mission = obs["mission"] if isinstance(obs["mission"], str) else obs["mission"].decode()
    tokens = torch.tensor(
        vocab.encode(mission, max_len=MAX_MISSION_LEN), dtype=torch.long
    ).unsqueeze(0).to(device)
    return img, direction, tokens


def run_episode(
    env,
    model: PolicyNetwork,
    vocab: Vocabulary,
    device: torch.device,
    seed: int,
    deterministic: bool = False,
) -> dict:
    """Run a single episode and return stats."""
    obs, _ = env.reset(seed=seed)
    hidden = model.init_hidden(1, device)
    done = False
    total_reward = 0.0
    n_steps = 0

    while not done:
        img, direction, tokens = obs_to_tensors(obs, vocab, device)
        with torch.no_grad():
            logits, value, new_hidden = model(img, direction, tokens, hidden)

        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()

        obs, reward, terminated, truncated, info = env.step(action.item())
        done = terminated or truncated
        total_reward += reward
        n_steps += 1
        hidden = new_hidden

    success = float(total_reward > 0)
    return {"reward": total_reward, "success": success, "steps": n_steps}


def evaluate_policy(
    model: PolicyNetwork,
    vocab: Vocabulary,
    device: torch.device,
    eval_seeds: list = EVAL_SEEDS,
    n_rollouts: int = N_ROLLOUTS_PER_CONFIG,
    deterministic: bool = False,
) -> dict:
    """
    Evaluate model on fixed configs.
    Returns per-config results and aggregate stats.
    """
    model.eval()
    env = make_eval_env()

    all_rewards = []
    all_successes = []
    per_config = []

    for cfg_seed in eval_seeds:
        config_rewards = []
        config_successes = []

        for rollout_idx in range(n_rollouts):
            # Use a deterministic episode seed derived from cfg + rollout
            ep_seed = cfg_seed * 1000 + rollout_idx
            result = run_episode(env, model, vocab, device, seed=ep_seed, deterministic=deterministic)
            config_rewards.append(result["reward"])
            config_successes.append(result["success"])

        config_mean_reward = float(np.mean(config_rewards))
        config_success_rate = float(np.mean(config_successes))
        per_config.append({
            "seed": cfg_seed,
            "mean_reward": config_mean_reward,
            "success_rate": config_success_rate,
            "rewards": config_rewards,
        })
        all_rewards.extend(config_rewards)
        all_successes.extend(config_successes)

    env.close()

    return {
        "per_config": per_config,
        "mean_reward": float(np.mean(all_rewards)),
        "std_reward": float(np.std(all_rewards)),
        "success_rate": float(np.mean(all_successes)),
        "std_success": float(np.std(all_successes)),
        "n_configs": len(eval_seeds),
        "n_rollouts": n_rollouts,
        "total_episodes": len(all_rewards),
    }


def evaluate_checkpoint(
    checkpoint_path: str,
    device_str: str = "cpu",
    deterministic: bool = False,
) -> dict:
    """Load checkpoint and evaluate."""
    device = torch.device(device_str)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    vocab = Vocabulary.from_state_dict(ckpt["vocab"])
    model = PolicyNetwork(vocab_size=len(vocab)).to(device)
    model.load_state_dict(ckpt["model"])

    results = evaluate_policy(model, vocab, device, deterministic=deterministic)
    results["checkpoint"] = checkpoint_path
    return results


def evaluate_all_algorithms(
    seeds: list = [0, 1, 2],
    device_str: str = "cpu",
    algorithms: list = ["reinforce", "ppo", "poly_ppo"],
):
    """
    Evaluate all algorithms across multiple seeds.
    Prints a summary table matching Table 1 format.
    """
    summary = {}
    all_results = {}

    for algo in algorithms:
        algo_rewards = []
        algo_successes = []
        all_results[algo] = []

        for seed in seeds:
            ckpt_path = CHECKPOINT_DIR / f"{algo}_seed{seed}.pt"
            if not ckpt_path.exists():
                print(f"WARNING: {ckpt_path} not found, skipping.")
                continue

            print(f"\nEvaluating {algo} seed={seed} ...")
            results = evaluate_checkpoint(str(ckpt_path), device_str=device_str)
            results["seed"] = seed
            results["algorithm"] = algo
            all_results[algo].append(results)

            algo_rewards.append(results["mean_reward"])
            algo_successes.append(results["success_rate"])

            print(
                f"  reward={results['mean_reward']:.4f}±{results['std_reward']:.4f}  "
                f"success={results['success_rate']:.3f}±{results['std_success']:.3f}"
            )

            # Save individual result
            out_path = RESULTS_DIR / f"{algo}_seed{seed}_eval.json"
            with open(out_path, "w") as f:
                # Remove large per-config rewards lists for brevity
                results_save = {k: v for k, v in results.items() if k != "per_config"}
                json.dump(results_save, f, indent=2)

        if algo_rewards:
            summary[algo] = {
                "mean_reward": float(np.mean(algo_rewards)),
                "std_reward": float(np.std(algo_rewards)),
                "success_rate": float(np.mean(algo_successes)),
                "std_success": float(np.std(algo_successes)),
                "seeds": seeds,
            }

    # Print summary table
    print("\n" + "=" * 70)
    print(f"{'Algorithm':<15} {'Avg Reward':>12} {'Success Rate':>14}")
    print("-" * 70)

    targets = {
        "reinforce": ("~0.73?", "~73.0%"),
        "ppo":       ("~0.46?", "~46.2%"),
        "poly_ppo":  ("~0.80?", "~80.2%"),
    }

    for algo in algorithms:
        if algo in summary:
            s = summary[algo]
            print(
                f"{algo:<15} "
                f"{s['mean_reward']:>8.4f}±{s['std_reward']:.4f}  "
                f"{s['success_rate']*100:>8.2f}%±{s['std_success']*100:.2f}%"
            )
            if algo in targets:
                print(f"  (Paper target: success {targets[algo][1]})")
        else:
            print(f"{algo:<15} (no results)")

    print("=" * 70)

    # Save full summary
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {RESULTS_DIR}/")

    return summary, all_results


def compare_to_table1(summary: dict):
    """Print comparison against Table 1 values from the paper."""
    table1 = {
        "reinforce": {"success_rate": 0.730},
        "ppo":       {"success_rate": 0.462},
        "poly_ppo":  {"success_rate": 0.802},
    }

    print("\n" + "=" * 70)
    print("Comparison to Paper Table 1 (GoTo environment)")
    print("=" * 70)
    print(f"{'Algorithm':<15} {'Ours':>10} {'Paper':>10} {'Diff':>10}")
    print("-" * 70)

    for algo, paper_vals in table1.items():
        if algo in summary:
            ours = summary[algo]["success_rate"]
            paper = paper_vals["success_rate"]
            diff = ours - paper
            sign = "+" if diff >= 0 else ""
            print(
                f"{algo:<15} "
                f"{ours*100:>8.2f}%   "
                f"{paper*100:>8.2f}%   "
                f"{sign}{diff*100:>7.2f}%"
            )
        else:
            print(f"{algo:<15} (not evaluated)")
    print("=" * 70)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", default="all",
                        choices=["all", "reinforce", "ppo", "poly_ppo"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", default=None,
                        help="Evaluate a single checkpoint")
    parser.add_argument("--n_configs", type=int, default=N_EVAL_CONFIGS)
    parser.add_argument("--n_rollouts", type=int, default=N_ROLLOUTS_PER_CONFIG)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()

    if args.checkpoint:
        results = evaluate_checkpoint(args.checkpoint, device_str=args.device,
                                      deterministic=args.deterministic)
        print(f"Reward: {results['mean_reward']:.4f} ± {results['std_reward']:.4f}")
        print(f"Success rate: {results['success_rate']*100:.2f}% ± {results['std_success']*100:.2f}%")
    else:
        algos = ["reinforce", "ppo", "poly_ppo"] if args.algo == "all" else [args.algo]
        summary, _ = evaluate_all_algorithms(
            seeds=args.seeds, device_str=args.device, algorithms=algos
        )
        compare_to_table1(summary)
  