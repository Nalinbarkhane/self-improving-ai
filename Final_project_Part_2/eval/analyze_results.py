"""
Results analysis — loads JSON result files and generates:
  1. Comparison tables (model × benchmark)
  2. Scaling curves (model size vs accuracy)
  3. Before/After Flow-GRPO comparison

Usage:
  python eval/analyze_results.py --results_dir results/ --output_dir presentation/
"""
import os
import re
import json
import glob
import argparse
import numpy as np

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick
    import seaborn as sns
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False
    print("Warning: matplotlib/pandas not installed. Text tables only.")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

MODEL_ORDER = [
    "Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.5-27B",
    "Qwen2.5-7B-Instruct",
]

BENCHMARK_ORDER = ["bamboogle", "twowiki", "hotpotqa", "musique", "avg", "gaia", "webshop"]

# Paper's AgentFlow numbers (from Table in the plan) for comparison
PAPER_NUMBERS = {
    "Qwen2.5-7B-Instruct": {
        "bamboogle": 58.4, "twowiki": 60.0, "hotpotqa": 51.3, "musique": 19.2,
        "avg": 47.2, "gaia": 17.2,
    }
}


def load_results(results_dir: str) -> list:
    """Load all JSON result files from the results directory."""
    records = []
    for path in glob.glob(os.path.join(results_dir, "*.json")):
        try:
            with open(path) as f:
                data = json.load(f)
            model = data.get("model", os.path.basename(path))
            model_short = model.split("/")[-1]
            for bench_name, metrics in data.get("benchmarks", {}).items():
                if isinstance(metrics, dict) and "exact_match" in metrics:
                    records.append({
                        "model":      model_short,
                        "benchmark":  bench_name,
                        "exact_match": metrics["exact_match"],
                        "f1":          metrics.get("f1", 0.0),
                        "n_samples":   metrics.get("n_samples", 0),
                        "source_file": os.path.basename(path),
                    })
                elif isinstance(metrics, dict) and "mean_reward" in metrics:
                    records.append({
                        "model":      model_short,
                        "benchmark":  "webshop",
                        "exact_match": metrics["mean_reward"] * 100,
                        "f1":          metrics.get("success_rate", 0.0),
                        "n_samples":   metrics.get("n_episodes", 0),
                        "source_file": os.path.basename(path),
                    })
        except Exception as e:
            print(f"  Warning: could not load {path}: {e}")
    return records


def extract_model_size(model_name: str) -> float:
    """Extract model size in billions from model name string."""
    match = re.search(r"(\d+\.?\d*)[Bb]", model_name)
    if match:
        return float(match.group(1))
    if "7B" in model_name or "7b" in model_name:
        return 7.0
    return 0.0


# ---------------------------------------------------------------------------
# Table generation
# ---------------------------------------------------------------------------

def make_comparison_table(records: list) -> None:
    """Print a formatted comparison table of model × benchmark results."""
    print("\n" + "="*80)
    print("AGENTFLOW RESULTS — EXACT MATCH ACCURACY (%)")
    print("="*80)

    # Group by model
    model_results = {}
    for r in records:
        m = r["model"]
        b = r["benchmark"]
        if m not in model_results:
            model_results[m] = {}
        model_results[m][b] = r["exact_match"]

    # Add paper numbers
    for model, benchmarks in PAPER_NUMBERS.items():
        key = f"[Paper] {model}"
        model_results[key] = benchmarks

    # Compute averages
    search_benches = ["bamboogle", "twowiki", "hotpotqa", "musique"]
    for m, results in model_results.items():
        scores = [results.get(b, 0) for b in search_benches if b in results]
        if scores:
            results["avg"] = sum(scores) / len(scores)

    # Print header
    benches = [b for b in BENCHMARK_ORDER if any(b in r for r in model_results.values())]
    header = f"{'Model':<35}" + "".join(f"{b:>12}" for b in benches)
    print(header)
    print("-" * len(header))

    # Print rows — sorted by model size then name
    for m in sorted(model_results.keys(), key=lambda x: extract_model_size(x)):
        row = f"{m:<35}"
        for b in benches:
            v = model_results[m].get(b, None)
            row += f"{v:>11.1f}%" if v is not None else f"{'—':>12}"
        print(row)

    print("="*80)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_scaling_curves(records: list, output_dir: str) -> None:
    """Plot accuracy vs model size for each benchmark."""
    if not HAS_PLOT:
        return

    search_records = [r for r in records
                      if r["benchmark"] in ["bamboogle","twowiki","hotpotqa","musique","avg"]
                      and "Qwen3.5" in r["model"]]

    if not search_records:
        print("No Qwen3.5 search results to plot.")
        return

    import pandas as pd
    df = pd.DataFrame(search_records)
    df["size_b"] = df["model"].apply(extract_model_size)
    df = df.sort_values("size_b")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    benchmarks_to_plot = ["bamboogle", "hotpotqa", "musique", "twowiki"]
    colors = sns.color_palette("husl", len(benchmarks_to_plot))

    # Left: per-benchmark scaling
    ax = axes[0]
    for i, bench in enumerate(benchmarks_to_plot):
        subset = df[df["benchmark"] == bench]
        if len(subset) > 0:
            ax.plot(subset["size_b"], subset["exact_match"],
                    marker="o", label=bench.capitalize(), color=colors[i], linewidth=2)
    ax.set_xlabel("Model Size (B parameters)", fontsize=12)
    ax.set_ylabel("Exact Match (%)", fontsize=12)
    ax.set_title("AgentFlow: Scaling across Qwen3.5", fontsize=13)
    ax.legend()
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)

    # Right: WebShop scaling
    ax = axes[1]
    ws_records = [r for r in records
                  if r["benchmark"] == "webshop" and "Qwen3.5" in r["model"]]
    if ws_records:
        df_ws = pd.DataFrame(ws_records)
        df_ws["size_b"] = df_ws["model"].apply(extract_model_size)
        df_ws = df_ws.sort_values("size_b")
        ax.plot(df_ws["size_b"], df_ws["exact_match"],
                marker="o", color="purple", linewidth=2, label="WebShop reward")
        ax.set_xlabel("Model Size (B parameters)", fontsize=12)
        ax.set_ylabel("Mean Task Reward × 100", fontsize=12)
        ax.set_title("WebShop: Scaling across Qwen3.5", fontsize=13)
        ax.legend()
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No WebShop data yet", ha="center", va="center", fontsize=14)
        ax.set_title("WebShop Results")

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "scaling_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def plot_flow_grpo_comparison(records: list, output_dir: str) -> None:
    """Bar chart: before vs after Flow-GRPO training."""
    if not HAS_PLOT:
        return

    # Find records from before and after training
    # Convention: checkpoint results have "checkpoint" in source_file
    before_records = [r for r in records if "checkpoint" not in r.get("source_file","")]
    after_records  = [r for r in records if "checkpoint" in r.get("source_file","")]

    if not after_records:
        print("No Flow-GRPO checkpoint results found for comparison.")
        return

    import pandas as pd
    benches = ["bamboogle", "twowiki", "hotpotqa", "musique", "webshop"]

    before_map = {r["benchmark"]: r["exact_match"] for r in before_records
                  if r["benchmark"] in benches and "0.8B" in r["model"]}
    after_map  = {r["benchmark"]: r["exact_match"] for r in after_records
                  if r["benchmark"] in benches}

    if not before_map or not after_map:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(benches))
    width = 0.35

    before_vals = [before_map.get(b, 0) for b in benches]
    after_vals  = [after_map.get(b, 0)  for b in benches]

    bars1 = ax.bar(x - width/2, before_vals, width, label="Qwen3.5-0.8B (no training)", color="#4C72B0", alpha=0.85)
    bars2 = ax.bar(x + width/2, after_vals,  width, label="+ Flow-GRPO + LoRA",           color="#DD8452", alpha=0.85)

    ax.set_xlabel("Benchmark", fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Flow-GRPO Training Effect on Qwen3.5-0.8B", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels([b.capitalize() for b in benches])
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Label bars with improvement
    for b1, b2, bval, aval in zip(bars1, bars2, before_vals, after_vals):
        if aval > bval:
            ax.annotate(f"+{aval-bval:.1f}",
                        xy=(b2.get_x() + b2.get_width()/2, aval),
                        ha="center", va="bottom", fontsize=9, color="green")

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "flow_grpo_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Analyze AgentFlow results")
    parser.add_argument("--results_dir",  default="results",      help="Directory with JSON results")
    parser.add_argument("--output_dir",   default="presentation", help="Where to save plots")
    parser.add_argument("--no_plots",     action="store_true",    help="Skip plot generation")
    args = parser.parse_args()

    print(f"Loading results from {args.results_dir}...")
    records = load_results(args.results_dir)
    print(f"Loaded {len(records)} result records.")

    if not records:
        print("No results found. Run eval/run_all_benchmarks.py first.")
        return

    make_comparison_table(records)

    if not args.no_plots:
        print("\nGenerating plots...")
        plot_scaling_curves(records, args.output_dir)
        plot_flow_grpo_comparison(records, args.output_dir)


if __name__ == "__main__":
    main()
