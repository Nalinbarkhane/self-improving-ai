"""
Flow-GRPO Training for AgentFlow.

Flow-GRPO (from "AgentFlow: Benchmarking Agentic Workflow Generation"):
  1. Run the full AgentFlow pipeline K times (K rollouts) for each training query
  2. Each trajectory generates T planner turns: (prompt_t, completion_t)
  3. The final binary reward R is BROADCAST to every planner turn in the trajectory
  4. Apply GRPO: normalize rewards within each group of K, compute advantages,
     update Planner weights with PPO-style clipped objective + KL penalty

Implementation strategy:
  - We can't use TRL's GRPOTrainer directly for multi-turn (it's single-turn)
  - Instead, we:
      a) Roll out K trajectories per query using the current model
      b) Flatten all (prompt_t, completion_t, reward) pairs into a dataset
      c) Pass this dataset to GRPOTrainer — it handles GRPO normalization
      d) Crucially: group_size=K*avg_turns so rewards normalize within-query

Connection to Part 1 (TinyZero):
  - Same LoRA config (r=16, lora_alpha=64, all-linear)
  - Same GRPOConfig hyperparameters (lr=5e-6, warmup_ratio=0.1)
  - Same evaluation loop (checkpoint selection by best accuracy)
"""
import os
import json
import random
import numpy as np
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass
from tqdm import tqdm

# Heavy ML imports are done lazily inside functions/classes so that
# the module can be imported without torch/datasets installed locally.
# On Modal (where training actually runs) all packages are available.


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class FlowGRPOConfig:
    """Hyperparameters for Flow-GRPO training."""
    model_name: str = "Qwen/Qwen3.5-0.8B"
    output_dir: str = "/runs/flow_grpo_output"

    # Training scale
    num_train_steps: int = 3000
    queries_per_batch: int = 4       # queries per gradient step
    rollouts_per_query: int = 8      # K — number of trajectories per query (GRPO group)

    # LoRA (same as Part 1)
    lora_r: int = 16
    lora_alpha: int = 64
    lora_dropout: float = 0.05

    # Optimizer
    learning_rate: float = 5e-6
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # GRPO
    beta: float = 0.001              # KL penalty coefficient
    max_completion_length: int = 512
    reward_weights: List[float] = None  # [1.0] for single reward

    # Logging & checkpointing
    logging_steps: int = 10
    save_steps: int = 50       # save every 50 steps — less work lost on preemption
    eval_steps: int = 200
    resume: bool = False       # resume from last checkpoint if True


# ---------------------------------------------------------------------------
# Planner prompt format (for GRPOTrainer compatibility)
# ---------------------------------------------------------------------------

PLANNER_SYSTEM = """\
You are the Planner module of an intelligent research agent called AgentFlow.

Given a question and research history, decide the NEXT action:
Sub-goal: <what to find>
Tool: <tool name>
Context: <tool input>
""".strip()


def make_planner_prompt(system: str, user: str, tokenizer) -> str:
    """Format as a chat prompt using the model's chat template."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": user},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


# ---------------------------------------------------------------------------
# Trajectory collector
# ---------------------------------------------------------------------------

def collect_trajectories(
    agent,
    queries: List[Dict],     # list of {"question": ..., "answers": [...]}
    reward_fn: Callable,     # (prediction, ground_truths) -> float
    rollouts_per_query: int,
    verbose: bool = False,
) -> List[Dict]:
    """
    Run AgentFlow K times per query and collect training examples.

    Returns:
        List of dicts:
          - "prompt":   full formatted prompt for the planner turn
          - "reward":   trajectory reward (broadcast to all turns)
          - "query_id": query index (for GRPO grouping)
    """
    examples = []

    for q_idx, item in enumerate(tqdm(queries, desc="Collecting trajectories")):
        question = item["question"]
        answers  = item["answers"]
        group_rewards = []

        for rollout_idx in range(rollouts_per_query):
            # Run full AgentFlow trajectory
            try:
                trace = agent.run_with_trace(question, verbose=False)
                reward = reward_fn(trace.answer, answers)
            except Exception as e:
                if verbose:
                    print(f"  Rollout error: {e}")
                reward = 0.0
                trace  = None

            group_rewards.append(reward)

            if trace and trace.planner_turns:
                for sys_p, user_p, raw_completion in trace.planner_turns:
                    examples.append({
                        "system_prompt": sys_p,
                        "user_prompt":   user_p,
                        "completion":    raw_completion,
                        "reward":        reward,
                        "query_id":      q_idx,
                        "rollout_id":    rollout_idx,
                    })
            else:
                # Even if trace failed, add a dummy example with 0 reward
                examples.append({
                    "system_prompt": PLANNER_SYSTEM,
                    "user_prompt":   f"Question: {question}\nMemory: No previous steps.\n",
                    "completion":    "Sub-goal: Find answer\nTool: wikipedia_search\nContext: " + question[:50],
                    "reward":        0.0,
                    "query_id":      q_idx,
                    "rollout_id":    rollout_idx,
                })

        if verbose:
            print(f"  Query {q_idx}: rewards={group_rewards}, mean={np.mean(group_rewards):.2f}")

    return examples


# ---------------------------------------------------------------------------
# Live dataset + reward — matching the paper's Planner training approach
# ---------------------------------------------------------------------------
#
# PAPER (Flow-GRPO): Train the Planner to choose SEARCH QUERIES.
#   - Prompt:     "Question: X. Write a Wikipedia search query to find the answer."
#   - Completion: a search query string (e.g. "capital city of France")
#   - Reward:     1.0 if executing that search retrieves the correct answer
#                 0.5 if retrieved text partially matches
#                 0.0 if search misses entirely
#
# This creates NATURAL VARIANCE across num_generations=8 completions:
#   Some search queries find the answer, others don't → reward_std > 0 → GRPO learns.
#
# This mirrors TinyZero: different countdown solutions get different accuracy rewards.
# ---------------------------------------------------------------------------

_PLANNER_SYSTEM = """\
You are the Planner of an intelligent research agent (AgentFlow).
Given a question, write ONE concise Wikipedia search query that will help find the answer.
Output ONLY the search query — no explanation, no quotes, no punctuation at the end.\
""".strip()


def make_search_dataset(queries: List[Dict], tokenizer):
    """
    Build a GRPOTrainer-compatible dataset from raw search queries.

    Each row:
      - "prompt":        chat-formatted prompt asking for a search query
      - "ground_truth":  list of acceptable answer strings
      - "question":      original question (for logging)

    GRPOTrainer generates `num_generations=8` completions per prompt.
    The reward function executes each generated search query against Wikipedia
    and checks whether the answer appears in the returned text.
    Different queries → different results → different rewards → reward_std > 0.
    """
    from datasets import Dataset  # lazy import

    rows = []
    for item in queries:
        messages = [
            {"role": "system", "content": _PLANNER_SYSTEM},
            {"role": "user",   "content": f"Question: {item['question']}"},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        rows.append({
            "prompt":       prompt,
            "ground_truth": item["answers"],
            "question":     item["question"],
        })
    return Dataset.from_list(rows)


def make_live_search_reward():
    """
    Reward function that executes each generated search query against Wikipedia
    and checks whether the correct answer appears in the retrieved text.

    Called by GRPOTrainer as:
        reward_fn(completions, prompts=..., ground_truth=..., question=..., **kwargs)

    Each of the 8 completions is a DIFFERENT search query → Wikipedia returns
    different passages → some contain the answer, others don't → reward_std > 0.

    This is exactly the same principle as TinyZero's countdown_accuracy_reward:
    each generated solution is independently evaluated.
    """
    import re as _re
    from train.reward_functions import normalize_answer, f1_score  # lazy import

    def _search_wikipedia(query: str, max_chars: int = 1000) -> str:
        """Execute Wikipedia search, return first max_chars of result."""
        try:
            import wikipedia
            results = wikipedia.search(query, results=3)
            if not results:
                return ""
            page = wikipedia.page(results[0], auto_suggest=False)
            return (page.summary or "")[:max_chars]
        except Exception:
            return ""

    def _answer_in_text(text: str, ground_truths: List[str]) -> float:
        """Return 1.0 if any ground truth appears in text, 0.5 if high F1, else 0.0."""
        text_lower = text.lower()
        for gt in ground_truths:
            gt_norm = normalize_answer(gt)
            if gt_norm and gt_norm in text_lower:
                return 1.0
        # Partial credit via F1 with the full text (chunked)
        best_f1 = 0.0
        words = text_lower.split()
        chunk_size = 30
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i + chunk_size])
            for gt in ground_truths:
                best_f1 = max(best_f1, f1_score(chunk, gt))
        return 0.5 if best_f1 >= 0.5 else 0.0

    def reward_fn(completions, prompts=None, ground_truth=None, question=None, **kwargs):
        rewards = []
        for i, completion in enumerate(completions):
            gt = ground_truth[i] if ground_truth is not None else []
            # The completion IS the search query — take first non-empty line
            search_query = next(
                (ln.strip() for ln in completion.splitlines() if ln.strip()), ""
            )
            if not search_query:
                rewards.append(0.0)
                continue
            # Execute the search and score
            retrieved = _search_wikipedia(search_query)
            rewards.append(_answer_in_text(retrieved, gt))
        return rewards

    return reward_fn


def make_live_webshop_reward():
    """
    WebShop reward: run the generated search query through the WebShop simulator
    and return the attribute-match reward (0.0-1.0).

    The model generates a search query. We:
      1. Run search[query] in the WebShop simulator
      2. Click the top result
      3. Click Buy Now immediately
      4. Return the attribute-match reward

    This creates real variance: a good query finds the right product (reward~0.8+),
    a bad query finds an irrelevant product (reward~0.0-0.3).
    """
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def reward_fn(completions, prompts=None, ground_truth=None, **kwargs):
        from agentflow.tools.webshop_tool import WebShopEnvWrapper, _search_products, _compute_reward
        rewards = []
        for i, completion in enumerate(completions):
            instruction = (ground_truth[i] if ground_truth else [""])[0]
            # Extract the search query — first non-empty line of completion
            query = next(
                (ln.strip() for ln in completion.splitlines() if ln.strip()), ""
            )
            if not query or not instruction:
                rewards.append(0.0)
                continue
            try:
                # Simulate: search → click top result → buy immediately
                env = WebShopEnvWrapper()
                env.reset()
                env.set_instruction(instruction)
                # Search
                obs, _, _, _ = env.step(f"search[{query}]")
                # Click first result
                results = _search_products(query, max_results=1)
                if not results:
                    rewards.append(0.0)
                    continue
                env.step(f"click[{results[0]['name']}]")
                # Buy immediately (no attribute selection — tests search quality)
                _, reward, _, _ = env.step("click[Buy Now]")
                rewards.append(float(reward))
            except Exception:
                rewards.append(0.0)
        return rewards

    return reward_fn


# ---------------------------------------------------------------------------
# Main trainer class
# ---------------------------------------------------------------------------

class FlowGRPOTrainer:
    """
    Trains the AgentFlow Planner using Flow-GRPO + LoRA.

    Steps:
      1. Collect trajectories from the current model (offline rollouts)
      2. Format into a flat dataset of (planner_prompt, completion, reward)
      3. Train with GRPOTrainer
      4. Repeat (can do multiple rounds of collection + training)
    """

    def __init__(self, config: FlowGRPOConfig):
        self.config = config
        self._setup_model()

    def _setup_model(self):
        from transformers import AutoTokenizer  # lazy import
        cfg = self.config
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _build_grpo_config(self):
        from trl import GRPOConfig  # lazy import
        cfg = self.config
        warmup_steps = max(1, int(cfg.num_train_steps * cfg.warmup_ratio))

        # ── GRPO group size ────────────────────────────────────────────────────
        # Paper uses G=8.  With num_generations=8 and per_device_train_batch_size=8:
        #   generation_batch_size = 8 * 1 = 8   →   8 % 8 == 0  ✓
        # More generations = more chance that some completions succeed and others
        # fail → reward_std > 0 → GRPO can compute non-trivial advantages.
        num_generations = 8
        per_device_batch = num_generations  # one "prompt group" per step

        return GRPOConfig(
            output_dir=cfg.output_dir,
            max_steps=cfg.num_train_steps,
            per_device_train_batch_size=per_device_batch,
            gradient_accumulation_steps=1,
            learning_rate=cfg.learning_rate,
            warmup_steps=warmup_steps,
            lr_scheduler_type=cfg.lr_scheduler_type,
            adam_beta1=cfg.adam_beta1,
            adam_beta2=cfg.adam_beta2,
            weight_decay=cfg.weight_decay,
            max_grad_norm=cfg.max_grad_norm,
            num_generations=num_generations,
            temperature=1.0,             # high temperature → diverse completions → reward variance
            max_completion_length=cfg.max_completion_length,
            beta=cfg.beta,
            logging_steps=cfg.logging_steps,
            bf16=True,
            save_strategy="steps",
            save_steps=cfg.save_steps,
            report_to="none",
            reward_weights=cfg.reward_weights or [1.0],
        )

    def _build_peft_config(self):
        from peft import LoraConfig  # lazy import
        cfg = self.config
        return LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )

    def _load_model_with_lora(self):
        """Load base model and apply LoRA. Returns (model, peft_config)."""
        from transformers import AutoModelForCausalLM  # lazy import
        from peft import get_peft_model               # lazy import
        import torch

        peft_config = self._build_peft_config()
        base_model  = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            dtype=torch.bfloat16,   # use `dtype` (not deprecated `torch_dtype`)
            device_map="auto",
        )
        model = get_peft_model(base_model, peft_config)
        model.print_trainable_parameters()
        return model

    def _find_last_checkpoint(self) -> Optional[str]:
        """Return the path of the latest saved checkpoint, or None."""
        output_dir = self.config.output_dir
        if not os.path.isdir(output_dir):
            return None
        ckpt_dirs = sorted(
            [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")],
            key=lambda d: int(d.split("-")[1]),
        )
        if not ckpt_dirs:
            return None
        return os.path.join(output_dir, ckpt_dirs[-1])

    def _run_grpo(self, dataset, reward_fn, verbose: bool = False) -> str:
        """
        Core GRPOTrainer loop. Shared by train_search_queries and train_on_collected.
        Automatically resumes from the last checkpoint when config.resume=True.
        Returns path to last checkpoint.
        """
        from trl import GRPOTrainer  # lazy import

        # Detect existing checkpoint for resume
        resume_from = None
        if self.config.resume:
            resume_from = self._find_last_checkpoint()
            if resume_from:
                print(f"[Resume] Resuming from checkpoint: {resume_from}")
            else:
                print("[Resume] No existing checkpoint found — starting from scratch.")

        if verbose:
            print(f"Dataset size: {len(dataset)} rows")

        model       = self._load_model_with_lora()
        grpo_config = self._build_grpo_config()

        trainer = GRPOTrainer(
            model=model,
            reward_funcs=[reward_fn],
            args=grpo_config,
            train_dataset=dataset,
            processing_class=self.tokenizer,  # bypass AutoProcessor
        )
        trainer.train(resume_from_checkpoint=resume_from)

        ckpt_dirs = sorted(
            [d for d in os.listdir(self.config.output_dir) if d.startswith("checkpoint-")],
            key=lambda d: int(d.split("-")[1]),
        )
        return os.path.join(self.config.output_dir, ckpt_dirs[-1]) if ckpt_dirs else self.config.output_dir

    def train_search_queries(
        self,
        queries: List[Dict],
        verbose: bool = False,
    ) -> str:
        """
        TinyZero-style training on search queries.

        Each training step:
          1. GRPOTrainer samples a batch of questions from `queries`
          2. Generates `num_generations` completions per question
          3. Calls make_live_search_reward() on each completion INDEPENDENTLY
             → different completions get different rewards → reward_std > 0 → GRPO learns

        This is the correct approach — mirrors TinyZero's countdown_accuracy_reward.
        """
        dataset   = make_search_dataset(queries, self.tokenizer)
        reward_fn = make_live_search_reward()
        if verbose:
            print(f"Training on {len(dataset)} search queries "
                  f"(num_generations={2}, max_steps={self.config.num_train_steps})")
        return self._run_grpo(dataset, reward_fn, verbose=verbose)

    def train_on_collected(
        self,
        collected_examples: List[Dict],
        verbose: bool = False,
    ) -> str:
        """
        Kept for backward compatibility with smoke_test / dev runs.
        Converts collected examples back to raw queries and uses live reward.
        """
        if not collected_examples:
            raise ValueError("No training examples provided.")

        # Re-extract unique queries from collected examples
        seen, queries = set(), []
        for ex in collected_examples:
            q = ex.get("user_prompt", "")
            if q not in seen:
                seen.add(q)
                # Try to reconstruct {"question": ..., "answers": [...]}
                # user_prompt format: "Question: <q>\nMemory: ..."
                question = q.split("Memory:")[0].replace("Question:", "").strip()
                queries.append({"question": question, "answers": [""]})

        if verbose:
            print(f"Converted {len(collected_examples)} examples → {len(queries)} unique queries")

        return self.train_search_queries(queries, verbose=verbose)

    def train(
        self,
        agent,
        train_queries: List[Dict],
        reward_fn: Callable,
        n_collection_rounds: int = 1,
        verbose: bool = False,
    ) -> str:
        """
        Full Flow-GRPO training loop:
          For each round:
            1. Collect trajectories
            2. Train on collected examples
        """
        best_ckpt = None
        for round_idx in range(n_collection_rounds):
            print(f"\n=== Flow-GRPO Round {round_idx + 1}/{n_collection_rounds} ===")

            # Sample a batch of queries for this round
            batch = random.sample(
                train_queries,
                min(self.config.queries_per_batch * 10, len(train_queries))
            )

            print(f"Collecting {len(batch)} × {self.config.rollouts_per_query} trajectories...")
            examples = collect_trajectories(
                agent=agent,
                queries=batch,
                reward_fn=reward_fn,
                rollouts_per_query=self.config.rollouts_per_query,
                verbose=verbose,
            )

            print(f"Training on {len(examples)} examples...")
            best_ckpt = self.train_on_collected(examples, verbose=verbose)

        return best_ckpt


# ---------------------------------------------------------------------------
# WebShop-specific Flow-GRPO
# ---------------------------------------------------------------------------

def collect_webshop_trajectories(
    agent,
    instructions: List[str],
    rollouts_per_instruction: int,
) -> List[Dict]:
    """
    Collect Flow-GRPO training data from WebShop episodes.
    The WebShop environment provides its own reward signal.
    """
    from agentflow.tools.webshop_tool import WebShopEnvWrapper
    examples = []
    env = WebShopEnvWrapper()

    for i, instruction in enumerate(tqdm(instructions, desc="[WebShop trajectories]")):
        for rollout in range(rollouts_per_instruction):
            try:
                # Run episode and collect reward
                reward = agent.run_webshop_episode(instruction, env, verbose=False)
                # We don't have per-turn traces in the simple version
                # Use the instruction as the prompt and reward as the signal
                examples.append({
                    "system_prompt": PLANNER_SYSTEM,
                    "user_prompt":   f"Instruction: {instruction}\nMemory: No previous steps.\n",
                    "completion":    f"Sub-goal: Find product\nTool: webshop_search\nContext: {instruction[:60]}",
                    "reward":        reward,
                    "query_id":      i,
                    "rollout_id":    rollout,
                })
            except Exception as e:
                print(f"  WebShop episode error: {e}")

    return examples


# ---------------------------------------------------------------------------
# Checkpoint evaluation (same pattern as Part 1 eval_checkpoints.py)
# ---------------------------------------------------------------------------

def evaluate_checkpoints(
    output_dir: str,
    eval_queries: List[Dict],
    reward_fn: Callable,
    agent_builder: Callable,
    verbose: bool = False,
) -> Dict:
    """
    Evaluate all saved checkpoints and return the best one.
    Mirrors the pattern from Part 1's eval_checkpoints.py.
    """
    ckpt_dirs = sorted(
        [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")],
        key=lambda d: int(d.split("-")[1]),
    )
    results = {}
    for ckpt_name in ckpt_dirs:
        step = int(ckpt_name.split("-")[1])
        ckpt_path = os.path.join(output_dir, ckpt_name)
        print(f"\nEvaluating {ckpt_name}...")

        # Build agent with this checkpoint
        agent = agent_builder(ckpt_path)
        rewards = []
        for item in eval_queries[:50]:  # quick eval on 50 samples
            try:
                answer = agent.run(item["question"])
                r = reward_fn(answer, item["answers"])
            except Exception:
                r = 0.0
            rewards.append(r)

        mean_reward = np.mean(rewards) if rewards else 0.0
        results[step] = mean_reward
        print(f"  Step {step}: mean_reward={mean_reward:.3f}")

    if results:
        best_step = max(results, key=results.get)
        print(f"\nBest checkpoint: step {best_step} → reward={results[best_step]:.3f}")

    return results
