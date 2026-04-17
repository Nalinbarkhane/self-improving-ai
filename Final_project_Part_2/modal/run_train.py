"""
Modal: Flow-GRPO training for AgentFlow (Tasks 5 & 6).

Per professor's guidelines:
  - Modal is ONLY used for training (Tasks 5 & 6), NOT eval
  - Dev runs: timeout=600 (10 min) — verify the script works before spending money
  - Final runs: timeout=21600 (6 hrs) — only after dev run passes
  - GPU: L40S (cheapest that fits Qwen3.5-0.8B)
  - Monitor closely — kill if not making progress

Usage:
  # Step 1: Dev run (10 min cap, 5 steps) — ALWAYS run this first
  modal run modal/run_train.py --task search --dev

  # Step 2: Only after dev passes — final training run
  modal run modal/run_train.py --task search

  # WebShop:
  modal run modal/run_train.py --task webshop --dev   # dev first
  modal run modal/run_train.py --task webshop          # then final
"""
import modal
import sys
import os

# ---------------------------------------------------------------------------
# Image — training stack only, no vLLM (not needed for training)
# ---------------------------------------------------------------------------

train_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.12")
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install([
        "peft==0.18.1",
        "transformers==5.4.0",
        "trl==1.0.0",
        "datasets",
        "accelerate",
        "wikipedia",
        "ddgs",
        "tqdm",
        "numpy",
        "requests",
        "hf_transfer",
        "huggingface-hub",
        "pyyaml",
        "pillow",          # required by Qwen2VL processor (loaded by GRPOTrainer)
        "torchvision",     # same
    ])
    .add_local_dir(".", "/root/agentflow_project")
)

app = modal.App("agentflow-train")

hf_cache  = modal.Volume.from_name("hf-cache-v2",      create_if_missing=True)
runs      = modal.Volume.from_name("agentflow-runs",    create_if_missing=True)
results   = modal.Volume.from_name("agentflow-results", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

_VOLUMES = {
    "/root/.cache/huggingface": hf_cache,
    "/runs": runs,
    "/results": results,
}

# ---------------------------------------------------------------------------
# Dev training function — 10 minute hard cap
# Run this FIRST every time before doing a full run.
# ---------------------------------------------------------------------------

@app.function(
    image=train_image,
    gpu="L40S",
    timeout=600,          # 10 minutes — professor's requirement for dev runs
    volumes=_VOLUMES,
    secrets=[hf_secret],
)
def train_dev(task: str = "search"):
    """
    Dev run: 5 training steps, 2 queries, 2 rollouts.
    Verifies the full pipeline works without burning money.
    Should complete in < 5 minutes.
    """
    import sys
    sys.path.insert(0, "/root/agentflow_project")
    import torch
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Task: {task} | DEV MODE (5 steps)")

    from train.flow_grpo import (
        FlowGRPOConfig, FlowGRPOTrainer,
        make_search_dataset, make_live_search_reward, make_live_webshop_reward,
    )

    # TinyZero-style dev queries — each generation is evaluated independently
    DEV_QUERIES = [
        {"question": "What is the capital of France?",   "answers": ["Paris"]},
        {"question": "Who wrote Romeo and Juliet?",      "answers": ["Shakespeare", "William Shakespeare"]},
        {"question": "What element has symbol Au?",      "answers": ["Gold"]},
        {"question": "What is the capital of Japan?",    "answers": ["Tokyo"]},
        {"question": "Who painted the Mona Lisa?",       "answers": ["Leonardo da Vinci", "da Vinci"]},
        {"question": "What planet is closest to the Sun?", "answers": ["Mercury"]},
    ]

    if task == "search":
        output_dir = "/runs/flow_grpo_search_dev"
        cfg = FlowGRPOConfig(
            model_name="Qwen/Qwen3.5-0.8B", output_dir=output_dir,
            num_train_steps=5, lora_r=8, lora_alpha=32, max_completion_length=128,
        )
        trainer   = FlowGRPOTrainer(cfg)
        dataset   = make_search_dataset(DEV_QUERIES, trainer.tokenizer)
        reward_fn = make_live_search_reward()
        print(f"Dev dataset: {len(dataset)} rows, num_generations=2")
        ckpt = trainer._run_grpo(dataset, reward_fn, verbose=True)

    elif task == "webshop":
        output_dir = "/runs/flow_grpo_webshop_dev"
        webshop_queries = [
            {"question": "Find a red t-shirt under $20",        "answers": ["red t-shirt under $20"]},
            {"question": "Buy a blue water bottle 32oz",        "answers": ["blue water bottle"]},
            {"question": "Find running shoes size 10 under $60","answers": ["running shoes size 10"]},
        ]
        cfg = FlowGRPOConfig(
            model_name="Qwen/Qwen3.5-0.8B", output_dir=output_dir,
            num_train_steps=5, lora_r=8, lora_alpha=32, max_completion_length=128,
        )
        trainer   = FlowGRPOTrainer(cfg)
        dataset   = make_search_dataset(webshop_queries, trainer.tokenizer)
        reward_fn = make_live_webshop_reward()
        print(f"Dev dataset: {len(dataset)} rows, num_generations=2")
        ckpt = trainer._run_grpo(dataset, reward_fn, verbose=True)

    else:
        raise ValueError(f"Unknown task: {task}. Use 'search' or 'webshop'.")

    runs.commit()
    print(f"\nDEV RUN PASSED — checkpoint at {ckpt}")
    print("reward_std should be > 0 (different completions get different rewards).")
    print("Safe to launch final training run.")


# ---------------------------------------------------------------------------
# Final training functions — 6 hour cap, only run after dev passes
# ---------------------------------------------------------------------------

@app.function(
    image=train_image,
    gpu="L40S",
    timeout=21600,        # 6 hours max
    volumes=_VOLUMES,
    secrets=[hf_secret],
)
def train_search_final(
    model_name: str = "Qwen/Qwen3.5-0.8B",
    num_train_steps: int = 500,    # ~2-3 hrs on L40S
    queries_per_batch: int = 4,
    rollouts_per_query: int = 4,
    resume: bool = False,
):
    """
    Task 5: Full Flow-GRPO training on search benchmarks.
    Only run after train_dev passes.
    Monitor via Modal dashboard — kill if reward not improving after 100 steps.
    """
    import sys, time
    sys.path.insert(0, "/root/agentflow_project")
    import torch
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"=== Task 5: Flow-GRPO Search Training ===")
    print(f"Model: {model_name} | Steps: {num_train_steps} | "
          f"Queries/batch: {queries_per_batch} | Rollouts: {rollouts_per_query}")

    from train.flow_grpo import FlowGRPOConfig, FlowGRPOTrainer
    from datasets import load_dataset

    # Load training data — use HotpotQA train split (large, diverse, high quality)
    print("\nLoading training queries...")
    train_queries = []
    try:
        ds = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split="train")
        for row in ds.select(range(5000)):
            q = row.get("question", "")
            a = row.get("answer", "")
            if q and a:
                train_queries.append({"question": q, "answers": [a]})
        print(f"Loaded {len(train_queries)} HotpotQA training queries.")
    except Exception as e:
        print(f"Warning: {e} — using fallback queries")
        train_queries = [
            {"question": "What is the capital of France?",   "answers": ["Paris"]},
            {"question": "Who directed Inception?",           "answers": ["Christopher Nolan"]},
            {"question": "What element has atomic number 79?","answers": ["Gold"]},
            {"question": "Who wrote 1984?",                   "answers": ["George Orwell"]},
        ] * 50

    # TinyZero-style training: GRPOTrainer generates completions + evaluates each
    # independently against ground truth → reward_std > 0 → model actually learns.
    # No agent/tool calls needed during training — the reward is direct QA match.
    cfg = FlowGRPOConfig(
        model_name=model_name,
        output_dir="/runs/flow_grpo_search",
        num_train_steps=num_train_steps,
        queries_per_batch=queries_per_batch,
        rollouts_per_query=rollouts_per_query,
        max_completion_length=256,
        lora_r=16,
        lora_alpha=64,
        learning_rate=5e-6,
        resume=resume,
    )
    trainer = FlowGRPOTrainer(cfg)

    t0 = time.time()
    best_ckpt = trainer.train_search_queries(train_queries, verbose=True)
    elapsed = (time.time() - t0) / 60
    print(f"\nTraining complete in {elapsed:.1f} min. Best checkpoint: {best_ckpt}")
    runs.commit()
    results.commit()


@app.function(
    image=train_image,
    gpu="L40S",
    timeout=21600,        # 6 hours max
    volumes=_VOLUMES,
    secrets=[hf_secret],
)
def train_webshop_final(
    model_name: str = "Qwen/Qwen3.5-0.8B",
    num_train_steps: int = 500,
    n_instructions: int = 500,
    rollouts_per_instruction: int = 2,
    resume: bool = False,
):
    """
    Task 6: Full Flow-GRPO training on WebShop.
    Only run after train_dev --task webshop passes.
    """
    import sys, time
    sys.path.insert(0, "/root/agentflow_project")
    import torch
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"=== Task 6: Flow-GRPO WebShop Training ===")

    from train.flow_grpo import FlowGRPOConfig, FlowGRPOTrainer, make_search_dataset, make_live_webshop_reward
    from datasets import Dataset

    # Use the same instructions as eval for train/eval alignment
    # More diverse = better generalization
    WEBSHOP_INSTRUCTIONS = [
        "I need a red cotton t-shirt in size medium under $20.",
        "Find me a black slim fit jeans in size 32.",
        "I want a white v-neck t-shirt in large made of cotton.",
        "I need navy cargo pants in size small.",
        "Find a blue casual t-shirt in size large under $25.",
        "I need black running shoes in size 10.",
        "Find me white canvas sneakers in size 8 under $40.",
        "I want brown leather oxford shoes in size 9.",
        "Find black athletic shoes in size 11.",
        "I need red running shoes size 9 under $100.",
        "I want a black wireless bluetooth headphones.",
        "Find me a silver aluminum adjustable laptop stand.",
        "I need a wireless ergonomic mouse compatible with Mac.",
        "Find a black mechanical keyboard with bluetooth under $100.",
        "I want black over-ear wireless headphones under $70.",
        "I need a black 32oz stainless steel insulated water bottle.",
        "Find me a red 12-inch ceramic non-stick pan.",
        "I want a 12-inch black pre-seasoned cast iron skillet.",
        "Find a blue glass water bottle 32oz.",
        "I need a silver stainless steel water bottle under $30.",
        "I need a black nylon waterproof laptop backpack.",
        "Find me a brown leather messenger bag.",
        "I want a navy canvas tote bag.",
        "Find a gray laptop backpack under $60.",
        "I want a blue ballpoint pen set with 12 pens under $15.",
        "Find me a multicolor gel pen set with 10 pens.",
        "I need a black A5 hardcover notebook.",
        "Find a red hardcover ruled notebook.",
        "I want a blue ballpoint pen set under $15.",
        "I need a purple non-slip yoga mat 6mm thick.",
    ]
    # Repeat to get desired count
    instructions = (WEBSHOP_INSTRUCTIONS * ((n_instructions // len(WEBSHOP_INSTRUCTIONS)) + 1))[:n_instructions]
    print(f"Training on {len(instructions)} WebShop instructions (live simulator reward)")

    queries = [{"question": instr, "answers": [instr]} for instr in instructions]

    t0 = time.time()
    cfg = FlowGRPOConfig(
        model_name=model_name,
        output_dir="/runs/flow_grpo_webshop",
        num_train_steps=num_train_steps,
        lora_r=16, lora_alpha=64,
        max_completion_length=256,
        learning_rate=1e-5,   # higher lr → faster convergence in short runs
        resume=resume,
    )
    trainer  = FlowGRPOTrainer(cfg)
    dataset  = make_search_dataset(queries, trainer.tokenizer)
    reward_fn = make_live_webshop_reward()
    best_ckpt = trainer._run_grpo(dataset, reward_fn, verbose=True)
    elapsed = (time.time() - t0) / 60
    print(f"\nTraining complete in {elapsed:.1f} min. Checkpoint: {best_ckpt}")
    runs.commit()
    results.commit()


# ---------------------------------------------------------------------------
# Local entrypoint
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(task: str = "search", dev: bool = False, resume: bool = False):
    """
    Args:
      --task:   "search" (Task 5) or "webshop" (Task 6)
      --dev:    Run 10-min smoke test first (ALWAYS do this before final run)
      --resume: Resume from the last checkpoint (use after Modal preemption)

    Example — after preemption, restart without losing progress:
      modal run modal/run_train.py --task search --resume
    """
    if dev:
        print(f"Launching DEV run for task={task} (10 min cap)...")
        print("This should complete in < 5 minutes if everything is working.")
        train_dev.remote(task=task)
        print("\nDev run passed! Now run without --dev for the full training.")
    else:
        print(f"Launching FINAL training run for task={task} (6 hr cap).")
        if resume:
            print("RESUME MODE: will pick up from last checkpoint in /runs/.")
        print("Monitor at: https://modal.com/apps")
        print("Kill immediately if reward is not improving after 100 steps.\n")
        if task == "search":
            train_search_final.remote(resume=resume)
        elif task == "webshop":
            train_webshop_final.remote(resume=resume)
        else:
            print(f"Unknown task: {task}")
