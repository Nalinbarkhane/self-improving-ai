"""
Master evaluation script — runs all benchmarks for all configured models.

Per professor's guidelines: eval runs locally against an inference provider API.
DO NOT use Modal for eval — only for training (Tasks 5 & 6).

Usage:
  # Set the inference API endpoint (professor will provide this)
  export INFERENCE_API_BASE="https://api.together.xyz/v1"   # or whatever provider
  export INFERENCE_API_KEY="your_key"

  # Task 2: Reproduce AgentFlow with Qwen-2.5-7B (25 samples — budget-conscious)
  python eval/run_all_benchmarks.py --task 2 --max_samples 25

  # Task 3: All Qwen3.5 models on search benchmarks
  python eval/run_all_benchmarks.py --task 3 --max_samples 25

  # Task 4: All Qwen3.5 models on WebShop
  python eval/run_all_benchmarks.py --task 4 --n_webshop_episodes 25

  # Task 5: Evaluate Flow-GRPO trained model
  python eval/run_all_benchmarks.py --task 5 --checkpoint /runs/flow_grpo_search/checkpoint-500

  # Single model/benchmark (useful for filling gaps)
  python eval/run_all_benchmarks.py --task 3 --model_filter "9B" --benchmark musique --max_samples 25
"""
import sys
import os
import json
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentflow.agent import AgentFlow
from agentflow.config import ModelConfig, AgentConfig
from benchmarks.bamboogle import BamboogleBenchmark
from benchmarks.twowiki    import TwoWikiBenchmark
from benchmarks.hotpotqa   import HotpotQABenchmark
from benchmarks.musique    import MuSiQueBenchmark
from benchmarks.gaia       import GAIABenchmark
from benchmarks.webshop_eval import evaluate_webshop
from agentflow.tools.webshop_tool import WebShopEnvWrapper


# ---------------------------------------------------------------------------
# Model configurations for each task
# ---------------------------------------------------------------------------

TASK2_MODEL = ModelConfig(
    model_name="Qwen/Qwen2.5-7B-Instruct",
    thinking_mode=False,
)

TASK3_MODELS = [
    ModelConfig(model_name="Qwen/Qwen3.5-0.8B", thinking_mode=False, max_tokens=512),
    ModelConfig(model_name="Qwen/Qwen3.5-2B",   thinking_mode=False, max_tokens=512),
    ModelConfig(model_name="Qwen/Qwen3.5-4B",   thinking_mode=True,  max_tokens=4000),
    ModelConfig(model_name="Qwen/Qwen3.5-9B",   thinking_mode=True,  max_tokens=4000),
    ModelConfig(model_name="Qwen/Qwen3.5-27B",  thinking_mode=True,  max_tokens=4000),
]

SEARCH_BENCHMARKS = [
    ("bamboogle",  BamboogleBenchmark,  "test",       100),
    ("twowiki",    TwoWikiBenchmark,    "validation", 200),
    ("hotpotqa",   HotpotQABenchmark,   "validation", 200),
    ("musique",    MuSiQueBenchmark,    "validation", 200),
]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def run_search_benchmarks(model_config: ModelConfig, max_samples: int = 200,
                          results_dir: str = "results") -> dict:
    """Run all search benchmarks for a single model."""
    agent_config = AgentConfig(tools=["wikipedia_search", "google_search"])
    agent = AgentFlow(model_config, agent_config)

    model_short = model_config.model_name.split("/")[-1]
    results = {"model": model_config.model_name, "benchmarks": {}}

    for bench_name, BenchClass, split, n in SEARCH_BENCHMARKS:
        print(f"\n{'='*60}")
        print(f"Model: {model_short}  |  Benchmark: {bench_name}")
        print(f"{'='*60}")
        try:
            benchmark = BenchClass()
            metrics = benchmark.evaluate(agent, split=split, max_samples=max_samples)
            results["benchmarks"][bench_name] = metrics
        except Exception as e:
            print(f"  ERROR: {e}")
            results["benchmarks"][bench_name] = {"error": str(e)}

    # Compute average EM across benchmarks
    em_scores = [v["exact_match"] for v in results["benchmarks"].values()
                 if "exact_match" in v]
    if em_scores:
        results["avg_exact_match"] = sum(em_scores) / len(em_scores)
        print(f"\n[{model_short}] Average EM: {results['avg_exact_match']:.1f}%")

    # Save results
    os.makedirs(results_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(results_dir, f"{model_short}_search_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {out_path}")
    return results


def run_single_benchmark(model_config: ModelConfig, benchmark: str,
                         max_samples: int = 100, results_dir: str = "results") -> dict:
    """Run ONE benchmark for ONE model. Used by Modal to keep jobs small."""
    bench_map = {
        "bamboogle": (BamboogleBenchmark, "test"),
        "twowiki":   (TwoWikiBenchmark,   "validation"),
        "hotpotqa":  (HotpotQABenchmark,  "validation"),
        "musique":   (MuSiQueBenchmark,   "validation"),
    }
    if benchmark not in bench_map:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    BenchClass, split = bench_map[benchmark]
    agent_config = AgentConfig(tools=["wikipedia_search", "google_search"])
    agent = AgentFlow(model_config, agent_config)
    model_short = model_config.model_name.split("/")[-1]

    print(f"\n{'='*60}\nModel: {model_short}  |  Benchmark: {benchmark}\n{'='*60}")
    try:
        metrics = BenchClass().evaluate(agent, split=split, max_samples=max_samples)
    except Exception as e:
        print(f"  ERROR: {e}")
        metrics = {"error": str(e)}

    out = {"model": model_config.model_name, "benchmarks": {benchmark: metrics}}
    os.makedirs(results_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(results_dir, f"{model_short}_{benchmark}_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved: {out_path}")
    return out


def run_gaia(model_config: ModelConfig, max_samples: int = 50,
             results_dir: str = "results") -> dict:
    """Run GAIA benchmark for a single model."""
    agent_config = AgentConfig(tools=["wikipedia_search", "google_search", "python_coder"])
    agent = AgentFlow(model_config, agent_config)
    model_short = model_config.model_name.split("/")[-1]

    print(f"\n{'='*60}\nGAIA | Model: {model_short}\n{'='*60}")
    try:
        benchmark = GAIABenchmark(level=1)
        metrics = benchmark.evaluate(agent, split="validation", max_samples=max_samples)
    except Exception as e:
        print(f"  GAIA ERROR: {e}")
        metrics = {"error": str(e)}

    results = {"model": model_config.model_name, "benchmarks": {"gaia": metrics}}
    os.makedirs(results_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(results_dir, f"{model_short}_gaia_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_webshop(model_config: ModelConfig, n_episodes: int = 500,
                results_dir: str = "results") -> dict:
    """Run WebShop evaluation for a single model."""
    agent_config = AgentConfig(webshop_mode=True, max_turns=15)
    # Pass no external env — agent builds its own and wires it to all tools
    agent = AgentFlow(model_config, agent_config)

    model_short = model_config.model_name.split("/")[-1]
    print(f"\n{'='*60}\nWebShop | Model: {model_short} | Episodes: {n_episodes}\n{'='*60}")

    os.makedirs(results_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(results_dir, f"{model_short}_webshop_{ts}.json")

    metrics = evaluate_webshop(agent, n_episodes=n_episodes, results_path=out_path)
    results = {"model": model_config.model_name, "benchmarks": {"webshop": metrics}}
    return results


# ---------------------------------------------------------------------------
# Task runners
# ---------------------------------------------------------------------------

def task2(args):
    """Task 2: Reproduce AgentFlow results with Qwen-2.5-7B."""
    print("\n" + "="*70)
    print("TASK 2: Reproduce AgentFlow (Qwen-2.5-7B-Instruct)")
    print("="*70)
    model = ModelConfig(
        model_name="Qwen/Qwen2.5-7B-Instruct",
        backend="openai_api",
        api_base=args.api_base,
        api_key=getattr(args, "api_key", "EMPTY"),
        thinking_mode=False,
    )
    run_search_benchmarks(model, max_samples=args.max_samples, results_dir=args.results_dir)
    if not args.skip_gaia:
        run_gaia(model, max_samples=50, results_dir=args.results_dir)


def task3(args):
    """Task 3: All Qwen3.5 models on search benchmarks."""
    print("\n" + "="*70)
    print("TASK 3: Qwen3.5 Scaling (Search Benchmarks)")
    print("="*70)
    models = TASK3_MODELS
    model_filter = getattr(args, "model_filter", None) or getattr(args, "model_size", None)
    if model_filter:
        models = [m for m in models if model_filter in m.model_name]

    bench_filter = getattr(args, "benchmark", None)
    for model_cfg in models:
        model_cfg.backend  = "openai_api"
        model_cfg.api_base = args.api_base
        model_cfg.api_key  = getattr(args, "api_key", "EMPTY")
        if bench_filter:
            run_single_benchmark(model_cfg, bench_filter,
                                 max_samples=args.max_samples, results_dir=args.results_dir)
        else:
            run_search_benchmarks(model_cfg, max_samples=args.max_samples, results_dir=args.results_dir)


def task4(args):
    """Task 4: All Qwen3.5 models on WebShop (no training)."""
    print("\n" + "="*70)
    print("TASK 4: WebShop Evaluation (No Training)")
    print("="*70)
    models = TASK3_MODELS
    model_filter = getattr(args, "model_filter", None) or getattr(args, "model_size", None)
    if model_filter:
        models = [m for m in models if model_filter in m.model_name]

    for model_cfg in models:
        model_cfg.backend  = "openai_api"
        model_cfg.api_base = args.api_base
        model_cfg.api_key  = getattr(args, "api_key", "EMPTY")
        run_webshop(model_cfg, n_episodes=args.n_webshop_episodes, results_dir=args.results_dir)


def task5(args):
    """Task 5: Evaluate Flow-GRPO trained model on search benchmarks."""
    print("\n" + "="*70)
    print("TASK 5: Flow-GRPO + LoRA (Search Benchmarks)")
    print("="*70)
    if not args.checkpoint:
        print("ERROR: --checkpoint required for task 5")
        return
    model = ModelConfig(
        model_name=args.checkpoint,  # points to merged checkpoint
        backend="openai_api",
        api_base=args.api_base,
        thinking_mode=False,
    )
    run_search_benchmarks(model, max_samples=args.max_samples, results_dir=args.results_dir)


def task6(args):
    """Task 6: Evaluate Flow-GRPO trained model on WebShop."""
    print("\n" + "="*70)
    print("TASK 6: Flow-GRPO + LoRA (WebShop)")
    print("="*70)
    if not args.checkpoint:
        print("ERROR: --checkpoint required for task 6")
        return
    model = ModelConfig(
        model_name=args.checkpoint,
        backend="openai_api",
        api_base=args.api_base,
        thinking_mode=False,
    )
    run_webshop(model, n_episodes=args.n_webshop_episodes, results_dir=args.results_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    # Read API config from environment (professor's inference provider)
    default_api_base = os.getenv("INFERENCE_API_BASE", "http://localhost:8000/v1")
    default_api_key  = os.getenv("INFERENCE_API_KEY",  "EMPTY")

    parser = argparse.ArgumentParser(description="AgentFlow benchmark evaluation")
    parser.add_argument("--task",     type=int, required=True, choices=[2,3,4,5,6],
                        help="Which task to run (2-6)")
    parser.add_argument("--api_base", default=default_api_base,
                        help="Inference API base URL (or set INFERENCE_API_BASE env var)")
    parser.add_argument("--api_key",  default=default_api_key,
                        help="Inference API key (or set INFERENCE_API_KEY env var)")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to trained checkpoint (tasks 5 & 6)")
    parser.add_argument("--max_samples", type=int, default=25,
                        help="Max samples per benchmark (default 25 — budget-conscious)")
    parser.add_argument("--n_webshop_episodes", type=int, default=25,
                        help="Number of WebShop episodes (default 25)")
    parser.add_argument("--model_filter", default=None,
                        help="Filter to specific model (e.g. '9B', 'Qwen3.5-4B')")
    parser.add_argument("--benchmark", default=None,
                        help="Run only this benchmark (e.g. 'musique')")
    parser.add_argument("--skip_gaia", action="store_true", default=True,
                        help="Skip GAIA (requires special HF access)")
    parser.add_argument("--results_dir", default="results",
                        help="Directory to save results JSON files")
    args = parser.parse_args()

    # Inject api_key into all model configs
    for m in TASK3_MODELS:
        m.api_key = args.api_key

    if args.api_base != default_api_base or args.api_base != "http://localhost:8000/v1":
        print(f"Using inference API: {args.api_base}")

    task_fn = {2: task2, 3: task3, 4: task4, 5: task5, 6: task6}
    task_fn[args.task](args)


if __name__ == "__main__":
    main()
