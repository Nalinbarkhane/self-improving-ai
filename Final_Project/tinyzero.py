import ast
import os
import re
import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from peft import LoraConfig, PeftModel
from trl import GRPOConfig, GRPOTrainer


# ---------------------------------------------------------------------------
# Prompt format — exactly matches TinyZero countdown.py qwen-instruct template
# https://github.com/Jiayi-Pan/TinyZero/blob/main/examples/data_preprocess/countdown.py
# ---------------------------------------------------------------------------

def make_prefix(nums, target):
    return (
        f"<|im_start|>system\nYou are a helpful assistant. You first thinks about the "
        f"reasoning process in the mind and then provides the user with the answer.<|im_end|>\n"
        f"<|im_start|>user\n Using the numbers {nums}, create an equation that equals {target}. "
        f"You can use basic arithmetic operations (+, -, *, /) and each number can only be used "
        f"once. Show your work in <think> </think> tags. And return the final answer in "
        f"<answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>.<|im_end|>\n"
        f"<|im_start|>assistant\nLet me solve this step by step.\n<think>"
    )


# ---------------------------------------------------------------------------
# Dataset — load from HuggingFace (same source as TinyZero)
# ---------------------------------------------------------------------------

def make_dataset(split_name: str, size: int) -> Dataset:
    """Load from Jiayi-Pan/Countdown-Tasks-3to4 and format for GRPOTrainer."""
    raw = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")

    if split_name == "train":
        raw = raw.select(range(size))
    else:  # eval — take from the end to avoid overlap with train
        raw = raw.select(range(len(raw) - size, len(raw)))

    def process(example):
        return {
            "prompt": make_prefix(example["nums"], example["target"]),
            "nums":   example["nums"],
            "target": example["target"],
        }

    return raw.map(process, remove_columns=raw.column_names)


# ---------------------------------------------------------------------------
# Safe AST-based evaluator (no exec/eval)
# ---------------------------------------------------------------------------

def _eval_node(node):
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ValueError("non-numeric constant")
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    if isinstance(node, ast.BinOp):
        left  = _eval_node(node.left)
        right = _eval_node(node.right)
        op    = node.op
        if isinstance(op, ast.Add):  return left + right
        if isinstance(op, ast.Sub):  return left - right
        if isinstance(op, ast.Mult): return left * right
        if isinstance(op, ast.Div):
            if right == 0:
                raise ZeroDivisionError
            return left / right
    raise ValueError(f"unsupported node: {type(node)}")


def safe_eval(expr: str) -> float:
    tree = ast.parse(expr.strip(), mode="eval")
    return _eval_node(tree.body)


def _extract_numbers_from_expr(expr: str) -> list:
    tree = ast.parse(expr.strip(), mode="eval")
    nums = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            nums.append(int(abs(node.value)))
    return nums


# ---------------------------------------------------------------------------
# Reward function — passed to GRPOTrainer
# GRPOTrainer forwards dataset columns (nums, target) as extra kwargs
# ---------------------------------------------------------------------------

def think_format_reward(completions, **kwargs):
    """Reward valid </think><answer>...</answer> structure.
    The prompt already ends with <think>, so completions only need </think> + <answer>.
    """
    rewards = []
    for completion in completions:
        has_close_think = bool(re.search(r"</think>", completion))
        has_answer      = bool(re.search(r"<answer>.*?</answer>", completion, re.DOTALL))
        rewards.append(1.0 if (has_close_think and has_answer) else 0.0)
    return rewards


def countdown_accuracy_reward(completions, nums=None, target=None, **kwargs):
    # The prompt ends with <think>, so completions start inside the think block.
    # We still search for <answer> anywhere in the completion.
    rewards = []
    for i, completion in enumerate(completions):
        n = nums[i]   if nums   is not None else []
        t = target[i] if target is not None else 0

        match = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL)
        reward = 0.0
        if match:
            expr = match.group(1).strip()
            try:
                result = safe_eval(expr)
                used   = _extract_numbers_from_expr(expr)
                if abs(result - t) < 1e-6:
                    if sorted(used) == sorted(n):
                        reward = 1.0   # exact: right value + right numbers
                    elif set(used).issubset(set(n)) and len(used) >= 2:
                        reward = 0.4   # right value, uses subset of correct numbers (≥2)
                    elif len(set(used) & set(n)) >= 2:
                        reward = 0.2   # right value, uses at least 2 correct numbers
                    # reward = 0 if model just outputs target directly (no correct numbers used)
            except Exception:
                pass
        rewards.append(reward)
    return rewards


# ---------------------------------------------------------------------------
# Callback: print sample completions during training
# ---------------------------------------------------------------------------

class ShowExamplesCallback(TrainerCallback):
    def __init__(self, tokenizer, every_n_steps: int = 25):
        self.tokenizer     = tokenizer
        self.every_n_steps = every_n_steps

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None or state.global_step % self.every_n_steps != 0:
            return

        # pick a fixed example for comparability across steps
        nums, target = [25, 10, 3, 7], 45
        prompt = make_prefix(nums, target)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        completion = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        match      = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL)
        answer     = match.group(1).strip() if match else "(none)"
        print(f"\n--- Step {state.global_step} | nums={nums} target={target} ---")
        print(completion[:600])
        print(f"Extracted answer: {answer}")
        print("---\n")


# ---------------------------------------------------------------------------
# Evaluate: greedy decode over dataset, return fraction correct
# ---------------------------------------------------------------------------

def evaluate(model, tokenizer, dataset, max_new_tokens=512, batch_size=8):
    if len(dataset) == 0:
        return 0.0
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    correct = 0
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i : i + batch_size]
        inputs = tokenizer(
            batch["prompt"], return_tensors="pt", padding=True, truncation=True
        ).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        for j, output in enumerate(outputs):
            new_tokens = output[inputs["input_ids"].shape[1]:]
            completion = tokenizer.decode(new_tokens, skip_special_tokens=True)
            match = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL)
            if match:
                expr = match.group(1).strip()
                try:
                    result = safe_eval(expr)
                    if abs(result - batch["target"][j]) < 1e-6:
                        correct += 1
                except Exception:
                    pass
    return correct / len(dataset)


def main():

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print("Loading datasets from Jiayi-Pan/Countdown-Tasks-3to4 …")
    # TODO: make a dataset for training
    train_data = make_dataset("train", size=8000)
    # TODO: make a dataset for evaluation
    eval_data  = make_dataset("eval",  size=200)


    print("\n=== Phase 1: Baseline Evaluation ===")
    # Remember to set the dtype to bfloat16 instead of the default float32
    #  bf16 a lot more GPU efficient than float32
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="auto"
    )

    baseline_acc = evaluate(base_model, tokenizer, eval_data)
    print(f"Baseline accuracy: {baseline_acc:.1%}")
    del base_model
    torch.cuda.empty_cache()


    # ── Phase 2: GRPO Training ──
    print("\n=== Phase 2: GRPO Fine-Tuning with LoRA ===")

    # config for a LoRA adapter we'll attach to our model
    peft_config = LoraConfig( # from PEFT
        r=16,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    training_args = GRPOConfig( # from TRL
        output_dir="/runs/countdown_grpo_output",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=5e-6, #
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        adam_beta1=0.9,
        adam_beta2=0.999,
        weight_decay=0.01,
        max_grad_norm=1.0,
        num_generations=8,
        max_completion_length=512, # will need to tune this for the task at hand
        beta=0.001,
        logging_steps=5,
        bf16=True,
        save_strategy="steps",
        save_steps=200,
        report_to="none",
        reward_weights=[2.0, 1.0],  # accuracy weighted 2x over format
    )

    trainer = GRPOTrainer( # from TRL
        model=model_name, # base model name, should automatically download to ~/.cache/huggingface
        # key aspect of TinyZero:
        #  - reward function 1: countdown_accuracy_reward: is the math correct? 0 or 1
        #  - reward function 2: think_format_reward: is the format of the output is correct (e.g. <think> tags are valid, but the math correctness may or may not be).
        reward_funcs=[countdown_accuracy_reward, think_format_reward],
        args=training_args,
        train_dataset=train_data,
        peft_config=peft_config, # integrate point between the TRL and PEFT libraries
    )

    trainer.add_callback(ShowExamplesCallback(tokenizer, every_n_steps=25))
    trainer.train()
    del trainer
    torch.cuda.empty_cache()

    # Because RL typically has high variance, its not necessarily the last checkpoint that's the best model
    # Need to go through evaluation phase runs our eval set on each checkpoint and picks the one with the highest accuracy
    # So even though we run for 1000 steps, its possible that the best model was at step 450.
    print("\n=== Phase 3: Evaluate All Checkpoints ===")


    output_dir = "/runs/countdown_grpo_output"
    ckpt_dirs = sorted(
        [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")],
        key=lambda d: int(d.split("-")[1]),
    )

    results = {}
    for ckpt_name in ckpt_dirs:
        ckpt_path = os.path.join(output_dir, ckpt_name)
        step = int(ckpt_name.split("-")[1])
        print(f"\nEvaluating {ckpt_name}...")
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, device_map="auto",
        )
        model = PeftModel.from_pretrained(base_model, ckpt_path)
        model = model.merge_and_unload()
        acc = evaluate(model, tokenizer, eval_data)
        results[step] = acc
        print(f"  Step {step}: {acc:.1%}")
        del model, base_model
        torch.cuda.empty_cache()

    if results:
        best_step = max(results, key=results.get)
        print(f"\nBest checkpoint: step {best_step} → {results[best_step]:.1%}")
        print(f"Baseline:  {baseline_acc:.1%}")
        print(f"Best LoRA: {results[best_step]:.1%}")
        print(f"Improvement: +{results[best_step] - baseline_acc:.1%}")


if __name__ == "__main__":
    main()
