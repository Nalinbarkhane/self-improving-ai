"""
Re-evaluate all saved checkpoints with relaxed accuracy metric:
counts any completion that produces the correct target value (ignores number usage).
"""
import json
import os
import re
import ast
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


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


def _eval_node(node):
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    if isinstance(node, ast.BinOp):
        left, right = _eval_node(node.left), _eval_node(node.right)
        op = node.op
        if isinstance(op, ast.Add):  return left + right
        if isinstance(op, ast.Sub):  return left - right
        if isinstance(op, ast.Mult): return left * right
        if isinstance(op, ast.Div):
            if right == 0: raise ZeroDivisionError
            return left / right
    raise ValueError(f"unsupported: {type(node)}")

def safe_eval(expr):
    return _eval_node(ast.parse(expr.strip(), mode="eval").body)


def make_eval_dataset(size=100):
    raw = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")
    raw = raw.select(range(len(raw) - size, len(raw)))
    def process(example):
        return {"prompt": make_prefix(example["nums"], example["target"]),
                "nums": example["nums"], "target": example["target"]}
    return raw.map(process, remove_columns=raw.column_names)


def evaluate(model, tokenizer, dataset, batch_size=8, max_new_tokens=256):
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    correct_exact = 0
    correct_value = 0
    for i in range(0, len(dataset), batch_size):
        batch = dataset[i : i + batch_size]
        inputs = tokenizer(batch["prompt"], return_tensors="pt",
                           padding=True, truncation=True).to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                     do_sample=False, pad_token_id=tokenizer.eos_token_id)
        for j, output in enumerate(outputs):
            new_tokens = output[inputs["input_ids"].shape[1]:]
            completion = tokenizer.decode(new_tokens, skip_special_tokens=True)
            match = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL)
            if match:
                expr = match.group(1).strip()
                try:
                    result = safe_eval(expr)
                    t = batch["target"][j]
                    if abs(result - t) < 1e-6:
                        correct_value += 1
                        used = []
                        for node in ast.walk(ast.parse(expr.strip(), mode="eval")):
                            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                                used.append(int(abs(node.value)))
                        if sorted(used) == sorted(batch["nums"][j]):
                            correct_exact += 1
                except Exception:
                    pass
    n = len(dataset)
    return correct_exact / n, correct_value / n


def get_base_model_from_ckpt(ckpt_path):
    """Read adapter_config.json to find which base model this checkpoint was trained on."""
    config_path = os.path.join(ckpt_path, "adapter_config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        return cfg.get("base_model_name_or_path", "Qwen/Qwen2.5-0.5B-Instruct")
    return "Qwen/Qwen2.5-0.5B-Instruct"


def main():
    output_dir = "/runs/countdown_grpo_output"

    print("Loading eval dataset …")
    eval_data = make_eval_dataset(size=100)

    # Checkpoints
    ckpt_dirs = sorted(
        [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")],
        key=lambda d: int(d.split("-")[1]),
    )
    print(f"\nFound {len(ckpt_dirs)} checkpoints\n")

    results = {}
    tokenizer_cache = {}
    for ckpt_name in ckpt_dirs:
        step = int(ckpt_name.split("-")[1])
        ckpt_path = os.path.join(output_dir, ckpt_name)
        model_name = get_base_model_from_ckpt(ckpt_path)

        if model_name not in tokenizer_cache:
            tokenizer_cache[model_name] = AutoTokenizer.from_pretrained(model_name)
        tokenizer = tokenizer_cache[model_name]

        print(f"Step {step:4d} [{model_name}] …", flush=True)
        base  = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto")
        model = PeftModel.from_pretrained(base, ckpt_path).merge_and_unload()
        exact, value = evaluate(model, tokenizer, eval_data)
        results[step] = (exact, value, model_name)
        print(f"  exact={exact:.1%}  value={value:.1%}")
        del model, base; torch.cuda.empty_cache()

    if results:
        best = max(results, key=lambda s: results[s][1])
        print(f"\nBest step (value acc): {best} → exact={results[best][0]:.1%}  value={results[best][1]:.1%}  model={results[best][2]}")


if __name__ == "__main__":
    main()
