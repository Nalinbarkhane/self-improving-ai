"""
LLM client module using OpenAI ChatGPT API.
The paper uses gpt-3.5-turbo-0125. We use gpt-3.5-turbo for availability.
"""

import os
import re
import time
from openai import OpenAI

# Set your API key: export OPENAI_API_KEY="your-key-here"
client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
    timeout=30,  # 30 second timeout for any API call
)

MODEL = "gpt-3.5-turbo"  # Same model family as the paper

MAX_RETRIES = 3
BASE_WAIT = 20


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


def pick_action(observation, look, inventory, valid_actions, trajectory=None, reflections=None):
    """
    Ask the LLM to pick the best action from valid actions.

    Implements the LLM Agent baseline from the paper (Section 4.1).
    """
    if not valid_actions:
        return None

    action_list = "\n".join(f"{i}: {a}" for i, a in enumerate(valid_actions))

    # Build trajectory context
    trajectory_context = ""
    if trajectory and len(trajectory) > 0:
        recent = trajectory[-10:]
        traj_lines = []
        for obs, act in recent:
            traj_lines.append(f"Observation: {obs[:200]}")
            traj_lines.append(f"Action taken: {act}")
        trajectory_context = f"\nYour recent trajectory:\n" + "\n".join(traj_lines) + "\n"

    # Build reflection context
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

    # Parse the integer index
    match = re.search(r'\d+', text)
    if match:
        idx = int(match.group())
        if 0 <= idx < len(valid_actions):
            return valid_actions[idx]

    return None


def generate_reflection(trajectory_text):
    """
    Generate a reflection on a failed game trajectory.

    Implements the Reflection agent baseline from the paper (Section 4.1).
    """
    prompt = f"""You will receive a log of unsuccessful gameplay:

{trajectory_text}

Please briefly identify the reasons for failure and provide a suggestion for improvement in the next round. Do not summarize the gameplay trajectory; respond with your suggestion in a single sentence."""

    result = _call_llm(prompt, temperature=0.1, max_tokens=150)
    if result is None:
        return "Try exploring new areas and collecting useful items."
    return result