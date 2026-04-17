"""
Modal: Run AgentFlow evaluation on a GPU instance.

This script:
  1. Launches a vLLM server for the model
  2. Runs the benchmarks pointing at that server
  3. Saves results to a Modal volume

Usage:
  # Task 2: Reproduce paper results
  modal run modal/run_eval.py --task 2 --model_name "Qwen/Qwen2.5-7B-Instruct"

  # Task 3: Qwen3.5 scaling (run for each size)
  modal run modal/run_eval.py --task 3 --model_name "Qwen/Qwen3.5-4B"

  # Task 4: WebShop
  modal run modal/run_eval.py --task 4 --model_name "Qwen/Qwen3.5-4B"
"""
import modal
import subprocess
import sys
import os
import time

# ---------------------------------------------------------------------------
# Modal image — includes AgentFlow + all benchmark dependencies
# ---------------------------------------------------------------------------

agentflow_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.12")
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install([
        "vllm>=0.8.0",
        "openai>=1.0.0",
        "transformers>=4.44.0",
        "datasets",
        "wikipedia",
        "ddgs",
        "tqdm",
        "numpy",
        "requests",
        "hf_transfer",
        "huggingface-hub",
        "gym>=0.26.0",
        "pyyaml",
    ])
    .add_local_dir(".", "/root/agentflow_project")
)

app = modal.App("agentflow-eval")

hf_cache = modal.Volume.from_name("hf-cache-v2",      create_if_missing=True)
runs     = modal.Volume.from_name("agentflow-runs",    create_if_missing=True)
results  = modal.Volume.from_name("agentflow-results", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")


# ---------------------------------------------------------------------------
# Single model × benchmark evaluation function
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Three separate functions — one per GPU tier — so small models use cheap GPUs
#
# Approximate Modal pricing:
#   L40S:      ~$2.46/hr  (0.8B, 2B, 4B, 7B)
#   A100-40GB: ~$3.72/hr  (9B)
#   A100-80GB: ~$5.58/hr  (27B only)
# ---------------------------------------------------------------------------

_EVAL_VOLUMES = {
    "/root/.cache/huggingface": hf_cache,
    "/results": results,
}
_TRAIN_EVAL_VOLUMES = {
    "/root/.cache/huggingface": hf_cache,
    "/runs":    runs,
    "/results": results,
}
_EVAL_KWARGS = dict(
    image=agentflow_image,
    volumes=_EVAL_VOLUMES,
    secrets=[hf_secret],
    timeout=3600 * 6,   # 6 hours — musique with large models needs ~5-6h for 100 samples
)


def _eval_body(model_name, benchmark, max_samples, n_webshop_episodes):
    """Shared implementation — called by all three GPU-tier functions."""
    import sys
    sys.path.insert(0, "/root/agentflow_project")
    _start_vllm_server(model_name)
    from agentflow.config import ModelConfig
    model_cfg = ModelConfig(
        model_name=model_name,
        backend="openai_api",
        api_base="http://localhost:8000/v1",
        thinking_mode=_needs_thinking(model_name),
    )
    if benchmark == "webshop":
        from eval.run_all_benchmarks import run_webshop
        run_webshop(model_cfg, n_episodes=n_webshop_episodes, results_dir="/results")
    else:
        from eval.run_all_benchmarks import run_single_benchmark
        run_single_benchmark(model_cfg, benchmark, max_samples=max_samples, results_dir="/results")
    results.commit()
    print(f"Done: {model_name} × {benchmark}")


@app.function(gpu="L40S", **_EVAL_KWARGS)
def run_eval_l40s(model_name: str, benchmark: str,
                  max_samples: int = 100, n_webshop_episodes: int = 100):
    """For 0.8B, 2B, 4B, 7B models — fits on L40S (~$2.46/hr)."""
    _eval_body(model_name, benchmark, max_samples, n_webshop_episodes)


@app.function(gpu="A100", **_EVAL_KWARGS)
def run_eval_a100(model_name: str, benchmark: str,
                  max_samples: int = 100, n_webshop_episodes: int = 100):
    """For 9B model — needs A100-40GB (~$3.72/hr)."""
    _eval_body(model_name, benchmark, max_samples, n_webshop_episodes)


@app.function(gpu="A100-80GB", **_EVAL_KWARGS)
def run_eval_a100_80gb(model_name: str, benchmark: str,
                       max_samples: int = 100, n_webshop_episodes: int = 100):
    """For 27B model — needs A100-80GB (~$5.58/hr)."""
    _eval_body(model_name, benchmark, max_samples, n_webshop_episodes)


def _spawn_eval(model_name: str, benchmark: str, **kwargs):
    """Route to the cheapest GPU that can run this model."""
    if "27B" in model_name:
        return run_eval_a100_80gb.spawn(model_name=model_name, benchmark=benchmark, **kwargs)
    if "9B" in model_name:
        return run_eval_a100.spawn(model_name=model_name, benchmark=benchmark, **kwargs)
    return run_eval_l40s.spawn(model_name=model_name, benchmark=benchmark, **kwargs)


def _start_vllm_server(model_name: str) -> None:
    """Launch vLLM server in a background process and wait until ready."""
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model",      model_name,
        "--port",       "8000",
        "--host",       "0.0.0.0",
        "--dtype",      "bfloat16",
        "--max-model-len", "16384",
        "--gpu-memory-utilization", "0.85",
        "--enforce-eager",  # disables torch.compile/AOT — avoids sympy hang, faster startup
    ]
    if _needs_thinking(model_name):
        cmd += ["--reasoning-parser", "qwen3"]

    import subprocess, time, requests
    proc = subprocess.Popen(cmd)

    # Wait up to 10 minutes (model load ~150s + eager-mode init ~30s)
    print("Waiting for vLLM server...")
    for _ in range(120):
        time.sleep(5)
        try:
            r = requests.get("http://localhost:8000/health", timeout=3)
            if r.status_code == 200:
                print("vLLM server ready!")
                return
        except Exception:
            pass
    raise RuntimeError("vLLM server failed to start within 5 minutes.")


def _needs_thinking(model_name: str) -> bool:
    return "Qwen3.5" in model_name and any(s in model_name for s in ["4B","9B","27B"])


# ---------------------------------------------------------------------------
# Task 5 & 6: Evaluate Flow-GRPO trained LoRA checkpoint
# Merges LoRA → serves via vLLM → runs benchmarks → saves results
# ---------------------------------------------------------------------------

train_image_with_vllm = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.12")
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install([
        "peft==0.18.1",
        "transformers==5.4.0",
        "trl==1.0.0",
        "vllm>=0.8.0",
        "openai>=1.0.0",
        "datasets",
        "wikipedia",
        "ddgs",
        "tqdm",
        "numpy",
        "requests",
        "hf_transfer",
        "huggingface-hub",
        "pyyaml",
        "accelerate",
    ])
    .add_local_dir(".", "/root/agentflow_project")
)


@app.function(
    image=train_image_with_vllm,
    gpu="A100",
    timeout=3600 * 4,
    volumes=_TRAIN_EVAL_VOLUMES,
    secrets=[hf_secret],
)
def eval_base_model_transformers(
    base_model: str = "Qwen/Qwen3.5-0.8B",
    task: str = "search",
    max_samples: int = 25,
    n_webshop_episodes: int = 25,
):
    """
    Run the BASE model (no LoRA) using the same transformers backend as eval_trained_checkpoint.
    This gives a FAIR baseline to compare against the trained model.
    Without this, baseline (DeepInfra API) vs trained (local transformers) is apples to oranges.
    """
    import sys, os
    sys.path.insert(0, "/root/agentflow_project")
    import torch
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Base model (no LoRA): {base_model} | Task: {task}")

    from agentflow.config import ModelConfig
    model_cfg = ModelConfig(
        model_name=base_model,
        backend="transformers",
        thinking_mode=False,
        max_tokens=512,
        temperature=0.7,
        top_p=0.95,
    )

    tag = "task5_baseline" if task == "search" else "task6_baseline"
    results_dir = f"/results/{tag}"
    os.makedirs(results_dir, exist_ok=True)

    if task == "search":
        from eval.run_all_benchmarks import run_search_benchmarks
        run_search_benchmarks(model_cfg, max_samples=max_samples, results_dir=results_dir)
    else:
        from eval.run_all_benchmarks import run_webshop
        run_webshop(model_cfg, n_episodes=n_webshop_episodes, results_dir=results_dir)

    results.commit()
    print(f"\nFair baseline eval complete. Results in /results/{tag}/")


@app.function(
    image=train_image_with_vllm,
    gpu="A100",
    timeout=3600 * 4,
    volumes=_TRAIN_EVAL_VOLUMES,
    secrets=[hf_secret],
)
def eval_trained_checkpoint(
    checkpoint_dir: str = "/runs/flow_grpo_search/checkpoint-500",
    base_model: str = "Qwen/Qwen3.5-0.8B",
    task: str = "search",        # "search" (Task 5) or "webshop" (Task 6)
    max_samples: int = 25,
    n_webshop_episodes: int = 25,
):
    """
    Tasks 5 & 6: Load LoRA checkpoint → run benchmarks using transformers backend.

    Uses transformers directly (no vLLM) to avoid architecture compatibility issues.
    Steps:
      1. Load base model + LoRA adapter from checkpoint_dir
      2. Run benchmarks using transformers backend
      3. Save results to /results/
    """
    import sys, os
    sys.path.insert(0, "/root/agentflow_project")
    import torch
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Checkpoint: {checkpoint_dir}")
    print(f"Base model: {base_model}")
    print(f"Task: {task}")

    # Use transformers backend with LoRA adapter directly (no merge needed)
    # ModelConfig with backend="transformers" loads the model locally
    from agentflow.config import ModelConfig
    model_cfg = ModelConfig(
        model_name=base_model,
        backend="transformers",
        thinking_mode=False,
        max_tokens=512,
        temperature=0.7,
        top_p=0.95,
    )

    # Monkey-patch the TransformersClient to load with LoRA adapter
    import agentflow.llm_client as llm_mod
    _orig_make = llm_mod.make_llm_client

    def _make_with_lora(cfg):
        client = llm_mod.TransformersClient(cfg)
        # Apply LoRA adapter on top of the loaded model
        from peft import PeftModel
        print(f"Loading LoRA adapter from {checkpoint_dir}...")
        client.model = PeftModel.from_pretrained(client.model, checkpoint_dir)
        client.model.eval()
        print("LoRA adapter loaded.")
        return client

    llm_mod.make_llm_client = _make_with_lora

    tag = "task5" if task == "search" else "task6"
    results_dir = f"/results/{tag}"
    os.makedirs(results_dir, exist_ok=True)

    if task == "search":
        from eval.run_all_benchmarks import run_search_benchmarks
        run_search_benchmarks(model_cfg, max_samples=max_samples, results_dir=results_dir)
    else:
        from eval.run_all_benchmarks import run_webshop
        run_webshop(model_cfg, n_episodes=n_webshop_episodes, results_dir=results_dir)

    results.commit()
    print(f"\nTask {tag} eval complete. Results in /results/{tag}/")


# ---------------------------------------------------------------------------
# Local entrypoint — launch parallel eval jobs
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    task: int = 3,
    model_name: str = "",
    benchmark: str = "",        # if set, only run this one benchmark
    max_samples: int = 100,
    n_webshop_episodes: int = 100,
    checkpoint: str = "",       # for tasks 5 & 6
    base_model: str = "Qwen/Qwen3.5-0.8B",
):
    """
    Launch one Modal job per (model, benchmark) pair — all in parallel.

    task 2: Qwen2.5-7B on all search benchmarks
    task 3: all Qwen3.5 sizes on all search benchmarks
    task 4: all Qwen3.5 sizes on WebShop
    """
    QWEN25_MODELS = ["Qwen/Qwen2.5-7B-Instruct"]
    QWEN35_MODELS = [
        "Qwen/Qwen3.5-0.8B",
        "Qwen/Qwen3.5-2B",
        "Qwen/Qwen3.5-4B",
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.5-27B",
    ]
    SEARCH_BENCHMARKS = ["bamboogle", "twowiki", "hotpotqa", "musique"]

    if task == 5:
        ckpt = checkpoint or "/runs/flow_grpo_search/checkpoint-500"
        print(f"Task 5: evaluating search checkpoint {ckpt}")
        print(f"Also running fair baseline (same setup, no LoRA)...")
        # Run both in parallel for fair comparison
        f1 = eval_base_model_transformers.spawn(
            base_model=base_model, task="search", max_samples=max_samples)
        f2 = eval_trained_checkpoint.spawn(
            checkpoint_dir=ckpt, base_model=base_model,
            task="search", max_samples=max_samples)
        f1.get(); f2.get()
        return

    if task == 6:
        ckpt = checkpoint or "/runs/flow_grpo_webshop/checkpoint-300"
        print(f"Task 6: evaluating WebShop checkpoint {ckpt}")
        print(f"Also running fair baseline (same setup, no LoRA)...")
        f1 = eval_base_model_transformers.spawn(
            base_model=base_model, task="webshop", n_webshop_episodes=n_webshop_episodes)
        f2 = eval_trained_checkpoint.spawn(
            checkpoint_dir=ckpt, base_model=base_model,
            task="webshop", n_webshop_episodes=n_webshop_episodes)
        f1.get(); f2.get()
        return

    if task == 2:
        models     = QWEN25_MODELS
        benchmarks = SEARCH_BENCHMARKS
    elif task == 3:
        models     = [model_name] if model_name else QWEN35_MODELS
        benchmarks = [benchmark] if benchmark else SEARCH_BENCHMARKS
    elif task == 4:
        models     = [model_name] if model_name else QWEN35_MODELS
        benchmarks = ["webshop"]
    else:
        print(f"Unknown task {task}")
        return

    jobs = [(m, b) for m in models for b in benchmarks]
    print(f"Task {task}: launching {len(jobs)} jobs in parallel...")
    for m, b in jobs:
        print(f"  {m} × {b}")

    futures = [
        _spawn_eval(m, b, max_samples=max_samples, n_webshop_episodes=n_webshop_episodes)
        for m, b in jobs
    ]

    for future in futures:
        future.get()

    print("\nAll jobs complete!")
    print("Download: modal volume get agentflow-results /results .")
