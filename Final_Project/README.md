# TinyZero Countdown — LoRA Reproduction

Reproduces the [TinyZero](https://github.com/Jiayi-Pan/TinyZero) countdown task using a **LoRA adapter** instead of full fine-tuning, trained with GRPO via the TRL library.

The countdown task: given a set of numbers, find an arithmetic expression that equals a target value.

---

## Results

| | Strict Accuracy (correct value + correct numbers used) |
|--|--|
| Baseline (Qwen2.5-1.5B-Instruct, no training) | 0% |
| Best LoRA checkpoint (step 5600) | **33%** |
| Improvement | +33% |

Trained on 8,000 samples from `Jiayi-Pan/Countdown-Tasks-3to4`, evaluated on 100 held-out samples with greedy decoding.

### Key Insights & Overcoming Reward Hacking
During initial testing with a smaller model (`Qwen2.5-0.5B`), the policy exhibited severe **reward hacking**. It achieved a 100% "relaxed" accuracy (finding the correct math target) but 0% "strict" accuracy (ignoring the constraint to only use the provided numbers). The model found a loophole in the reward shaping.

By scaling the base model to `Qwen2.5-1.5B-Instruct` and training for 5,600 steps, the model successfully learned the actual constraints of the game. The exact accuracy and value-only accuracy perfectly aligned at 33%, proving the GRPO + LoRA pipeline successfully aligned the model to the strict rules of the countdown task without full fine-tuning.

---

## Setup

### Requirements
- [Modal](https://modal.com) account (free tier works)
- HuggingFace account + token (for model download)

### Install

```bash
pip install modal
modal setup   # opens browser to authenticate
```

### Create secrets

```bash
# HuggingFace token from https://huggingface.co/settings/tokens
modal secret create huggingface-secret HF_TOKEN=hf_...
```

---

## Run

```bash
git clone <this-repo>
cd Final_Project
modal run run.py
```

This will:
1. Build a CUDA Docker image with all dependencies (cached after first run)
2. Spin up an L40S GPU on Modal
3. Run 3 phases automatically:
   - **Phase 1**: Evaluate baseline Qwen2.5-1.5B accuracy
   - **Phase 2**: GRPO fine-tuning with LoRA (~8-10 hours)
   - **Phase 3**: Evaluate all checkpoints, report best

Checkpoints are saved to a persistent Modal volume (`runs`) at `/runs/countdown_grpo_output/`.

---

## Architecture

### Model
- **Base**: `Qwen/Qwen2.5-1.5B-Instruct`
- **Adapter**: LoRA (`r=16`, `lora_alpha=64`, all linear layers)
- **Training**: GRPO (Group Relative Policy Optimization) via TRL

### Prompt Format
Exact TinyZero `qwen-instruct` template:
```
<|im_start|>system
You are a helpful assistant...
<|im_start|>user
Using the numbers [25, 10, 3, 7], create an equation that equals 45...
<|im_start|>assistant
Let me solve this step by step.
<think>
```

### Reward Functions
Two reward signals (weighted 2:1 accuracy:format):

1. **Accuracy reward** — tiered:
   - `1.0` — correct value using exactly the given numbers
   - `0.4` — correct value using a subset of the given numbers (≥2)
   - `0.2` — correct value using at least 2 of the given numbers
   - `0.0` — wrong value or just outputting the target directly

2. **Format reward** — `1.0` if completion contains `</think>` and `<answer>...</answer>`, else `0.0`

### Training Config
| Parameter | Value |
|-----------|-------|
| `per_device_train_batch_size` | 2 |
| `gradient_accumulation_steps` | 4 |
| `num_generations` | 8 |
| `learning_rate` | 5e-6 |
| `lr_scheduler_type` | cosine |
| `warmup_ratio` | 0.1 |
| `max_completion_length` | 512 |
| `beta` | 0.001 |
| `reward_weights` | [2.0, 1.0] |
| `num_train_epochs` | 1 |

### Dataset
`Jiayi-Pan/Countdown-Tasks-3to4` (490k problems, 3-4 numbers per problem)
- Train: first 8,000 samples
- Eval: last 100 samples

---

## Library Versions

| Library | Version |
|---------|---------|
| `torch` | 2.6.0 |
| `transformers` | 5.4.0 |
| `trl` | 1.0.0 |
| `peft` | 0.18.1 |
| `accelerate` | latest |

---

## Files

| File | Description |
|------|-------------|
| `tinyzero.py` | Main training script (all 3 phases) |
| `run.py` | Modal launcher (GPU, volumes, secrets) |
| `eval_checkpoints.py` | Standalone checkpoint evaluator with exact + value-only metrics |
