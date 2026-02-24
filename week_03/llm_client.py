"""
LLM client module using OpenAI ChatGPT API.
The paper uses gpt-3.5-turbo-0125. We use gpt-3.5-turbo for availability.

Provides:
- pick_action: Single action selection (for LLM/Reflection baselines)
- get_action_probabilities: Action probability distribution (for MC-DML)
- generate_reflection: Reflection generation (for Reflection baseline + MC-DML)
"""

import os
import re
import time
import math
from openai import OpenAI

# Set your API key: export OPENAI_API_KEY="your-key-here"
client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
    timeout=30,
)

MODEL = "gpt-3.5-turbo"

MAX_RETRIES = 3
BASE_WAIT = 20

# Paper: softmax temperature for normalizing log probs (Appendix B)
SOFTMAX_TEMP = 5
# Paper: default log probability for actions not in top-k (Appendix B)
DEFAULT_LOG_PROB = -10


def _call_llm(prompt, temperature=0.1, max_tokens=10):
    """Call OpenAI ChatGPT with retry logic and timeout."""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=30,
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "rate" in error_str.lower():
                wait_time = BASE_WAIT * (attempt + 1)
                print(f"  [RATE LIMIT] Waiting {wait_time}s (attempt {attempt+1}/{MAX_RETRIES})...")
                time.sleep(wait_time)
            else:
                print(f"  [LLM ERROR] {e}")
                return None

    print(f"  [LLM ERROR] Max retries exceeded")
    return None


def _call_llm_with_logprobs(prompt, temperature=0, max_tokens=5, top_logprobs=20):
    """
    Call OpenAI ChatGPT and return logprobs for top tokens.
    
    Used by MC-DML to get action probability distributions.
    Paper (Section 3.1): "We query the LLM for the index of the optimal action
    and retrieve the log probabilities for the top 20 tokens at that index."
    """
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                logprobs=True,
                top_logprobs=top_logprobs,
                timeout=30,
            )

            # Extract logprobs from the first token position
            content = response.choices[0]
            if content.logprobs and content.logprobs.content:
                first_token = content.logprobs.content[0]
                token_logprobs = {}
                for tlp in first_token.top_logprobs:
                    token_logprobs[tlp.token.strip()] = tlp.logprob
                return token_logprobs

            return None

        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "rate" in error_str.lower():
                wait_time = BASE_WAIT * (attempt + 1)
                print(f"  [RATE LIMIT] Waiting {wait_time}s (attempt {attempt+1}/{MAX_RETRIES})...")
                time.sleep(wait_time)
            else:
                print(f"  [LLM LOGPROB ERROR] {e}")
                return None

    return None


def _softmax(log_probs, temperature=SOFTMAX_TEMP):
    """Apply softmax with temperature to a list of log probabilities."""
    scaled = [lp / temperature for lp in log_probs]
    max_val = max(scaled)
    exps = [math.exp(s - max_val) for s in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def get_action_probabilities(observation, look, inventory, valid_actions,
                              in_trial_memory=None, cross_trial_memory=None):
    """
    Get a probability distribution over valid actions from the LLM.
    
    This is the core LLM policy for MC-DML (Section 3.1, Equation 3):
    LLM(a|Mi, Mc, p) - the action probability distribution.
    
    Args:
        observation: Current observation text
        look: Current look description
        inventory: Current inventory
        valid_actions: List of valid action strings
        in_trial_memory: (prev_obs, prev_action, curr_obs) tuple or None
        cross_trial_memory: List of reflection strings or None
    
    Returns:
        Dict mapping action string -> probability
    """
    if not valid_actions:
        return {}

    action_list = "\n".join(f"{i}: {a}" for i, a in enumerate(valid_actions))

    # Build in-trial memory context (paper Section 3.1: Mi = (o_{t-1}, a_{t-1}, o_t))
    memory_context = ""
    if in_trial_memory:
        prev_obs, prev_action, curr_obs = in_trial_memory
        memory_context = f"\nYour previous observation: {prev_obs[:200]}\nYour previous action: {prev_action}\nYour current observation: {curr_obs[:200]}\n"

    # Build cross-trial memory context (paper Section 3.1)
    reflection_context = ""
    if cross_trial_memory and len(cross_trial_memory) > 0:
        reflection_context = (
            f"\nYour memory about this game is:\n"
            + "\n".join(f"- {r}" for r in cross_trial_memory)
            + "\n"
        )

    # Prompt matching paper's Appendix C.1
    prompt = f"""You are a player in a text-based adventure game. Your task is to evaluate and select actions that are promising based on the given context.
{reflection_context}
You are now facing the following state:
{look}

Inventory: {inventory}
{memory_context}
Considering the current state and previous memories, please select the action most worth exploring from the following list:
{action_list}

Respond by providing the index of the action only. Your response should be a single integer, without any extra formatting, spaces, punctuation, or text."""

    # Try to get logprobs
    token_logprobs = _call_llm_with_logprobs(prompt, temperature=0, max_tokens=5, top_logprobs=20)

    if token_logprobs is not None:
        # Map token indices to action log probabilities
        action_log_probs = []
        for i in range(len(valid_actions)):
            idx_str = str(i)
            if idx_str in token_logprobs:
                action_log_probs.append(token_logprobs[idx_str])
            else:
                action_log_probs.append(DEFAULT_LOG_PROB)

        # Normalize with softmax (paper: temperature=5)
        probs = _softmax(action_log_probs, temperature=SOFTMAX_TEMP)
        return {a: p for a, p in zip(valid_actions, probs)}

    # Fallback: uniform distribution if logprobs unavailable
    uniform_prob = 1.0 / len(valid_actions)
    return {a: uniform_prob for a in valid_actions}


def pick_action(observation, look, inventory, valid_actions, trajectory=None, reflections=None):
    """
    Ask the LLM to pick the best action from valid actions.
    Implements the LLM Agent baseline from the paper (Section 4.1).
    """
    if not valid_actions:
        return None

    action_list = "\n".join(f"{i}: {a}" for i, a in enumerate(valid_actions))

    trajectory_context = ""
    if trajectory and len(trajectory) > 0:
        recent = trajectory[-10:]
        traj_lines = []
        for obs, act in recent:
            traj_lines.append(f"Observation: {obs[:200]}")
            traj_lines.append(f"Action taken: {act}")
        trajectory_context = f"\nYour recent trajectory:\n" + "\n".join(traj_lines) + "\n"

    reflection_context = ""
    if reflections and len(reflections) > 0:
        reflection_context = (
            f"\nYour memory from previous attempts at this game:\n"
            + "\n".join(f"- {r}" for r in reflections)
            + "\n"
        )

    prompt = f"""You are a player in a text-based adventure game. Your goal is to explore and maximize your score.

Current state:
{look}

Inventory:
{inventory}

Observation:
{observation}
{trajectory_context}{reflection_context}
Choose the best action to take from the following list. Consider exploration, item collection, and puzzle solving.

Available actions:
{action_list}

Respond with ONLY the index number of your chosen action. Your response should be a single integer, nothing else."""

    text = _call_llm(prompt, temperature=0.1, max_tokens=10)
    if text is None:
        return None

    match = re.search(r'\d+', text)
    if match:
        idx = int(match.group())
        if 0 <= idx < len(valid_actions):
            return valid_actions[idx]

    return None


def generate_reflection(trajectory_text):
    """
    Generate a reflection on a failed game trajectory.
    Matches paper's Appendix C.2 prompt.
    """
    prompt = f"""You will receive a log of unsuccessful gameplay:

{trajectory_text}

Please briefly identify the reasons for failure and provide a suggestion for improvement in the next round. Do not summarize the gameplay trajectory; respond with your suggestion in a single sentence."""

    result = _call_llm(prompt, temperature=0.1, max_tokens=150)
    if result is None:
        return "Try exploring new areas and collecting useful items."
    return result
