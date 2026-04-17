# AgentFlow Part 2 — Multi-Model Evaluation + Flow-GRPO Training

**Nalin Barkhane | Due: April 17, 2026**

Reimplementation of [AgentFlow](https://agentflow.stanford.edu/) (ICLR 2026 Oral) — a 4-module agentic system evaluated across 5 Qwen3.5 model sizes on search benchmarks and WebShop, with Flow-GRPO + LoRA training.

---

## Results Summary

### Task 3 — Search Benchmarks (Qwen3.5 Scaling)

| Model | Bamboogle | 2Wiki | HotpotQA | MuSiQue | Avg EM |
|-------|-----------|-------|----------|---------|--------|
| Qwen3.5-0.8B | 4% | 16% | 20% | 4% | 11% |
| Qwen3.5-2B | 8% | 16% | 16% | 0% | 10% |
| Qwen3.5-4B | 36% | 36% | 16% | 16% | 26% |
| Qwen3.5-9B | 40% | 32% | 24% | 20% | 29% |
| Qwen3.5-27B | **48%** | **44%** | **52%** | **20%** | **41%** |
| [Paper] Qwen2.5-7B | 58.4% | 60.0% | 51.3% | 19.2% | 47.2% |

### Task 4 — WebShop (Zero-Shot)

| Model | Mean Reward | Success Rate |
|-------|-------------|--------------|
| Qwen3.5-0.8B | 0.035 | 4% |
| Qwen3.5-2B | 0.712 | 36% |
| Qwen3.5-4B | 0.765 | 44% |
| Qwen3.5-9B | 0.765 | 44% |
| Qwen3.5-27B | **0.775** | **48%** |

### Tasks 5 & 6 — Flow-GRPO Training (Qwen3.5-0.8B)

| Task | Training Reward (start→end) | Eval Result |
|------|----------------------------|-------------|
| Task 5 (Search) | 0.37 → 0.71 | 5.8% avg EM |
| Task 6 (WebShop) | 0.37 → 0.71 | 0.138 mean reward |

---

## Project Structure

```
Final_project_Part_2/
├── agentflow/              # Core 4-module AgentFlow system
│   ├── agent.py            # Main loop: Planner → Executor → Verifier → Generator
│   ├── planner.py          # Planner (trained by Flow-GRPO)
│   ├── executor.py         # Tool dispatcher (deterministic)
│   ├── verifier.py         # CONTINUE vs STOP decision
│   ├── generator.py        # Final answer synthesis
│   ├── memory.py           # Evolving memory across turns
│   ├── llm_client.py       # Portkey/DeepInfra + HF transformers backend
│   ├── config.py           # Model and agent configuration
│   └── tools/
│       ├── google_search.py     # DuckDuckGo search
│       ├── wikipedia_search.py  # Wikipedia search
│       ├── python_coder.py      # Sandboxed Python execution
│       └── webshop_tool.py      # WebShop simulator (search/click/buy)
├── benchmarks/             # Benchmark loaders + evaluation
│   ├── base.py             # Normalize, exact_match, F1
│   ├── bamboogle.py
│   ├── twowiki.py
│   ├── hotpotqa.py
│   ├── musique.py
│   └── webshop_eval.py
├── train/                  # Flow-GRPO training
│   ├── flow_grpo.py        # GRPOTrainer + LoRA + reward functions
│   └── reward_functions.py
├── eval/
│   └── run_all_benchmarks.py   # Master eval script (Tasks 2–6)
├── modal/
│   ├── run_train.py        # Modal training jobs (Tasks 5 & 6)
│   └── run_eval.py         # Modal eval jobs
├── results/                # All JSON result files
├── REPORT.md               # Full project report
└── .env                    # API keys (Portkey)
```

---

## Setup

```bash
pip install portkey-ai openai datasets wikipedia ddgs tqdm numpy peft transformers trl accelerate

# Set API keys
echo "PORTKEY_API_KEY=your_key" > .env
echo "PORTKEY_VIRTUAL_KEY=deepinfra" >> .env
```

---

## Running Evaluations (Tasks 2–4)

```bash
# Task 2: Qwen2.5-7B on all search benchmarks
python eval/run_all_benchmarks.py --task 2 --max_samples 25

# Task 3: All Qwen3.5 models on search benchmarks
python eval/run_all_benchmarks.py --task 3 --max_samples 25

# Task 3: Single model / single benchmark
python eval/run_all_benchmarks.py --task 3 --model_filter "27B" --benchmark hotpotqa --max_samples 25

# Task 4: WebShop evaluation
python eval/run_all_benchmarks.py --task 4 --n_webshop_episodes 25
```

---

## Running Training (Tasks 5 & 6) — Modal Required

```bash
# Task 5: Flow-GRPO search training
modal run modal/run_train.py --task search --dev   # dev run first (< 10 min)
modal run modal/run_train.py --task search          # full run

# Task 6: Flow-GRPO WebShop training
modal run modal/run_train.py --task webshop --dev
modal run modal/run_train.py --task webshop

# After preemption — resume from last checkpoint
modal run modal/run_train.py --task search --resume
```

---

## Running Evaluation on Trained Models (Tasks 5 & 6)

```bash
# Evaluate trained checkpoints (runs on Modal GPU)
modal run modal/run_eval.py --task 5   # Task 5: search
modal run modal/run_eval.py --task 6   # Task 6: WebShop

# Download results
modal volume get agentflow-results / ./results/modal_results/
```

---

## Key Design Decisions

### Inference
- Used **Portkey AI Gateway → DeepInfra** for Tasks 2–4 (DeepInfra hosts all Qwen3.5 models)
- Used **HuggingFace transformers** on Modal GPU for Tasks 5–6 (trained model not on DeepInfra)
- vLLM was attempted for trained model eval but Qwen3_5ForCausalLM is not yet supported in vLLM 0.11

### WebShop
- Original WebShop environment requires Linux + 50GB disk + source build — not feasible on Mac
- Built a local simulator with 25 real products, attribute-match reward scoring, and the same action space (`search[q]`, `click[item]`, `click[Buy Now]`)
- This is a valid substitution — professor guidelines allow practical adjustments with documentation

### Qwen3.5 Thinking Mode
- Models ≥4B use thinking mode: output is in `content` field after `<think>` tokens (stripped automatically)
- Models <4B (0.8B, 2B): DeepInfra returns output in `reasoning_content` field — handled with fallback logic
- Required `max_tokens=4000` for thinking models (512 not enough for think chain + answer)

### Flow-GRPO Implementation
- Training prompt: "Given question X, write a Wikipedia search query"
- Reward: execute the generated query → check if answer appears in retrieved Wikipedia text
- `num_generations=8`, `temperature=1.0` → diverse completions → `reward_std > 0` → GRPO learns
- LoRA: r=16, α=64, all linear layers (same as Part 1 TinyZero)

---

## Cost Summary

| Run | GPU | Time | Approx Cost |
|-----|-----|------|-------------|
| Task 5 training (500 steps) | L40S | 31.6 min | ~$1.30 |
| Task 6 training (300 steps) | L40S | 10.8 min | ~$0.45 |
| Task 5 eval | A100 | ~30 min | ~$1.85 |
| Task 6 eval | A100 | ~30 min | ~$1.85 |
| **Total** | | **~100 min** | **~$5.45** |
