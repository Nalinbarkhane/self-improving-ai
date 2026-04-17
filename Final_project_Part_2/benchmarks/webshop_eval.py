"""
WebShop evaluation — runs the AgentFlow agent on WebShop test instructions
and reports mean task reward (0-1) and success rate.

Uses a local product simulator with attribute-match reward scoring.
Reward = fraction of instruction requirements (color, size, material, price) satisfied.
"""
import json
import numpy as np
from typing import List, Dict, Any, Optional
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Diverse test instructions (covers different product categories & attributes)
# ---------------------------------------------------------------------------

WEBSHOP_TEST_INSTRUCTIONS = [
    # Clothing
    "I need a red cotton t-shirt in size medium under $20.",
    "Find me a black slim fit jeans in size 32.",
    "I want a white v-neck t-shirt in large made of cotton.",
    "I need navy cargo pants in size small.",
    "Find a blue casual t-shirt in size large under $25.",
    # Footwear
    "I need black running shoes in size 10.",
    "Find me white canvas sneakers in size 8 under $40.",
    "I want brown leather oxford shoes in size 9.",
    "Find black athletic shoes in size 11.",
    "I need red running shoes size 9 under $100.",
    # Electronics
    "I want a black wireless bluetooth headphones.",
    "Find me a silver aluminum adjustable laptop stand.",
    "I need a wireless ergonomic mouse compatible with Mac.",
    "Find a black mechanical keyboard with bluetooth under $100.",
    "I want black over-ear wireless headphones under $70.",
    # Kitchen
    "I need a black 32oz stainless steel insulated water bottle.",
    "Find me a red 12-inch ceramic non-stick pan.",
    "I want a 12-inch black pre-seasoned cast iron skillet.",
    "Find a blue glass water bottle 32oz.",
    "I need a silver stainless steel water bottle under $30.",
    # Bags
    "I need a black nylon waterproof laptop backpack.",
    "Find me a brown leather messenger bag.",
    "I want a navy canvas tote bag.",
    "Find a gray laptop backpack under $60.",
    "I need a black crossbody leather bag.",
    # Stationery
    "I want a blue ballpoint pen set with 12 pens under $15.",
    "Find me a multicolor gel pen set with 10 pens.",
    "I need a black A5 hardcover notebook.",
    "Find a red hardcover ruled notebook.",
    "I want a blue ballpoint pen set under $15.",
]


def load_webshop_sessions(split: str = "test", max_samples: Optional[int] = None) -> List[Dict]:
    """
    Load WebShop task instructions.
    Uses local diverse test instructions (real WebShop env is Linux-only).
    """
    sessions = [{"instruction": instr, "session_id": str(i)}
                for i, instr in enumerate(WEBSHOP_TEST_INSTRUCTIONS)]
    if max_samples and max_samples < len(sessions):
        sessions = sessions[:max_samples]
    print(f"[WebShop] Using {len(sessions)} test instructions.")
    return sessions


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate_webshop(
    agent,
    n_episodes: int = 500,
    split: str = "test",
    verbose: bool = False,
    results_path: Optional[str] = None,
) -> Dict[str, float]:
    """
    Evaluate an AgentFlow agent on WebShop.

    Reward = fraction of instruction requirements (color, size, material, price) satisfied.
    Success rate = fraction of episodes with reward >= 0.8 (near-perfect match).

    Args:
        agent:        AgentFlow instance with webshop_mode=True
        n_episodes:   Number of test episodes to run
        verbose:      Print per-episode details
        results_path: If set, save results JSON here
    """
    sessions = load_webshop_sessions(split=split, max_samples=n_episodes)

    rewards = []
    episode_results = []

    for i, session in enumerate(tqdm(sessions, desc="[WebShop]")):
        instruction = session["instruction"]

        try:
            reward = agent.run_webshop_episode(
                instruction=instruction,
                verbose=verbose,
            )
        except Exception as e:
            print(f"[WebShop] Episode {i} error: {e}")
            reward = 0.0

        rewards.append(reward)
        episode_results.append({
            "episode":     i,
            "instruction": instruction,
            "reward":      reward,
        })

        if verbose or (i + 1) % 5 == 0:
            print(f"  Episode {i+1}/{len(sessions)}: reward={reward:.3f}  "
                  f"(running avg: {np.mean(rewards):.3f})")

    mean_reward  = float(np.mean(rewards)) if rewards else 0.0
    # Success = reward >= 0.8 (all or nearly all requirements met)
    success_rate = float(np.mean([r >= 0.8 for r in rewards])) if rewards else 0.0

    results = {
        "mean_reward":  mean_reward,
        "success_rate": success_rate * 100,
        "n_episodes":   len(rewards),
        "episodes":     episode_results,
    }

    print(f"\n[WebShop] Mean reward: {mean_reward:.3f}  "
          f"Success rate (>=0.8): {success_rate*100:.1f}%  "
          f"(n={len(rewards)})")

    if results_path:
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[WebShop] Results saved to {results_path}")

    return results
