"""
Main orchestration script for BabyAI-GoTo Polychromic Objectives experiment.

Runs all 5 phases:
  1. Pretrain on expert demonstrations (Minari)
  2. Train REINFORCE
  3. Train PPO
  4. Train Poly-PPO
  5. Evaluate and compare to Table 1

Usage:
  python main.py                          # Run all phases, all algos, seeds 0-2
  python main.py --phase pretrain         # Only pretrain
  python main.py --phase rl --algo ppo    # Only train PPO
  python main.py --phase eval             # Only evaluate
  python main.py --seeds 0 1             # Specific seeds
  python main.py --steps 500000          # Shorter training run
"""

import argparse
import time
import json
from pathlib import Path

import torch

from model import Vocabulary
from pretrain import pretrain
from train_rl import train_reinforce, train_ppo, train_poly_ppo, KL_COEF, TOTAL_STEPS
from evaluate import evaluate_all_algorithms, compare_to_table1

CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
CHECKPOINT_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

PRETRAIN_CKPT = str(CHECKPOINT_DIR / "pretrain_final.pt")


def load_vocab(pretrain_ckpt: str = PRETRAIN_CKPT) -> Vocabulary:
    ckpt = torch.load(pretrain_ckpt, map_location="cpu", weights_only=False)
    return Vocabulary.from_state_dict(ckpt["vocab"])


def phase_pretrain(args):
    print("\n" + "=" * 60)
    print("PHASE 1: Pretraining on expert demonstrations")
    print("=" * 60)
    t0 = time.time()
    pretrain(
        dataset_id=args.dataset,
        seed=args.seeds[0],
        device_str=args.device,
    )
    print(f"Pretraining done in {(time.time()-t0)/60:.1f} min")


def phase_rl(args, algo: str):
    print("\n" + "=" * 60)
    print(f"PHASE 2-4: Training {algo.upper()}")
    print("=" * 60)

    vocab = load_vocab()

    for seed in args.seeds:
        print(f"\n--- Seed {seed} ---")
        t0 = time.time()

        if algo == "reinforce":
            train_reinforce(
                vocab=vocab,
                pretrain_checkpoint=PRETRAIN_CKPT,
                seed=seed,
                device_str=args.device,
                total_steps=args.steps,
            )
        elif algo == "ppo":
            train_ppo(
                vocab=vocab,
                pretrain_checkpoint=PRETRAIN_CKPT,
                seed=seed,
                device_str=args.device,
                total_steps=args.steps,
            )
        elif algo == "poly_ppo":
            train_poly_ppo(
                vocab=vocab,
                pretrain_checkpoint=PRETRAIN_CKPT,
                seed=seed,
                device_str=args.device,
                total_steps=args.steps,
                kl_coef=args.kl_coef,
            )

        elapsed = (time.time() - t0) / 60
        print(f"  Seed {seed} done in {elapsed:.1f} min")


def phase_eval(args):
    print("\n" + "=" * 60)
    print("PHASE 5: Evaluation")
    print("=" * 60)

    algos = args.algos if args.algos else ["reinforce", "ppo", "poly_ppo"]
    summary, _ = evaluate_all_algorithms(
        seeds=args.seeds,
        device_str=args.device,
        algorithms=algos,
    )
    compare_to_table1(summary)

    # Save summary with timestamp
    ts = time.strftime("%Y%m%d_%H%M%S")
    out = RESULTS_DIR / f"summary_{ts}.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {out}")


def run_all(args):
    total_t0 = time.time()

    # Phase 1: Pretrain
    if not Path(PRETRAIN_CKPT).exists() or args.force_pretrain:
        phase_pretrain(args)
    else:
        print(f"Skipping pretrain — checkpoint exists at {PRETRAIN_CKPT}")
        print("(use --force_pretrain to re-run)")

    # Phase 2-4: RL training
    algos = args.algos if args.algos else ["reinforce", "ppo", "poly_ppo"]
    for algo in algos:
        phase_rl(args, algo)

    # Phase 5: Evaluate
    phase_eval(args)

    total_elapsed = (time.time() - total_t0) / 3600
    print(f"\nTotal experiment time: {total_elapsed:.2f} hours")


def main():
    parser = argparse.ArgumentParser(description="Polychromic Objectives — BabyAI-GoTo experiment")

    parser.add_argument(
        "--phase",
        choices=["all", "pretrain", "rl", "eval"],
        default="all",
        help="Which phase to run",
    )
    parser.add_argument(
        "--algos",
        nargs="+",
        choices=["reinforce", "ppo", "poly_ppo"],
        default=None,
        help="Which algorithms to run (default: all three)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="Random seeds to use (default: 0 1 2)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device: cpu, cuda, mps",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=TOTAL_STEPS,
        help=f"Total RL training steps per seed (default: {TOTAL_STEPS})",
    )
    parser.add_argument(
        "--kl_coef",
        type=float,
        default=KL_COEF,
        help=f"KL penalty coefficient for Poly-PPO (default: {KL_COEF})",
    )
    parser.add_argument(
        "--dataset",
        default="minigrid/BabyAI-GoTo/optimal-v0",
        help="Minari dataset ID for pretraining",
    )
    parser.add_argument(
        "--force_pretrain",
        action="store_true",
        help="Force re-running pretraining even if checkpoint exists",
    )

    args = parser.parse_args()

    # Auto-detect device
    if args.device == "auto":
        if torch.cuda.is_available():
            args.device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            args.device = "mps"
        else:
            args.device = "cpu"
    print(f"Using device: {args.device}")

    if args.phase == "all":
        run_all(args)
    elif args.phase == "pretrain":
        phase_pretrain(args)
    elif args.phase == "rl":
        algos = args.algos if args.algos else ["reinforce", "ppo", "poly_ppo"]
        for algo in algos:
            phase_rl(args, algo)
    elif args.phase == "eval":
        phase_eval(args)


if __name__ == "__main__":
    main()
