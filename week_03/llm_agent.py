"""
LLM Agent Baseline

From the paper (Section 4.1, Baseline 7):
"We employ the LLM directly as the agent to interact with the environment,
aiming to assess potential data contamination within the LLM. In this setting,
the LLM selects actions from the valid action set based on the current trajectory
history to complete the game. We set the temperature of the LLM to 0 and select
the action with the highest output probability."

Additional detail from Appendix B:
"If the agent repeats the same action in the same state five consecutive times,
it switches to a random action."
"""

import random
import time
from game_env import GameEnv
from llm_client import pick_action
from db import (get_rom_path, create_episode, log_step,
                finish_episode)
from logger import start_log, stop_log

# If a single LLM call takes longer than this, flag it
STEP_TIMEOUT_WARNING = 30  # seconds


def run_llm_agent(game_name, run_id=1, max_steps=500, verbose=True):
    """
    Run the LLM Agent baseline on a single game.
    """
    log_path = start_log(game_name, "llm_agent", run_id)

    rom_path = get_rom_path(game_name)
    env = GameEnv(rom_path)
    episode_id = create_episode(game_name, "llm_agent", run_id)

    if verbose:
        print(f"\n{'='*60}")
        print(f"LLM Agent | Game: {game_name} | Run: {run_id}")
        print(f"{'='*60}")

    obs = env.reset()
    look, inv = env.get_observation()

    if verbose:
        print(f"Initial: {look[:100]}...")
        print(f"{'─'*60}")

    trajectory = []
    repeat_count = 0
    last_action = None
    last_obs = None
    episode_start = time.time()

    for step in range(max_steps):
        step_start = time.time()

        valid_actions = env.get_valid_actions()

        if not valid_actions:
            if verbose:
                print(f"  Step {step}: No valid actions. Ending.")
            break

        # Ask LLM to pick an action
        action = pick_action(
            observation=obs,
            look=look,
            inventory=inv,
            valid_actions=valid_actions,
            trajectory=trajectory,
        )

        llm_time = time.time() - step_start
        source = "LLM"

        # Handle LLM failure
        if action is None:
            action = random.choice(valid_actions)
            source = "RANDOM"

        # Repeated action detection
        if action == last_action and obs == last_obs:
            repeat_count += 1
        else:
            repeat_count = 0

        if repeat_count >= 5:
            action = random.choice(valid_actions)
            repeat_count = 0
            source = "REPEAT->RND"

        last_action = action
        last_obs = obs

        # Take the action
        obs, reward, done, info = env.step(action)
        look, inv = env.get_observation()
        score = env.get_score()

        # Log to database
        log_step(
            episode_id=episode_id,
            step_num=step,
            observation=obs[:500],
            look=look[:500],
            inventory=inv[:200],
            action_taken=action,
            reward=reward,
            cumulative_score=score,
            valid_actions=valid_actions,
        )

        trajectory.append((obs[:200], action))

        step_time = time.time() - step_start
        elapsed = time.time() - episode_start

        if verbose:
            reward_str = f" ★ +{reward}" if reward > 0 else ""
            slow_warn = " ⚠️  SLOW!" if llm_time > STEP_TIMEOUT_WARNING else ""
            print(f"  {step:3d} | {source:>11s} | {action:<25s} | "
                  f"score={score:3d}{reward_str} | "
                  f"{step_time:.1f}s{slow_warn}")

        if done:
            if verbose:
                print(f"\n  >>> GAME OVER at step {step}. Final score: {score}")
            break

    final_score = env.get_score()
    max_score = env.get_max_score()
    total_time = time.time() - episode_start

    finish_episode(episode_id, env.total_reward, final_score, step + 1, max_score)

    if verbose:
        print(f"{'─'*60}")
        print(f"  Result: {final_score}/{max_score} in {step+1} steps ({total_time:.0f}s)")

    env.close()
    print(f"  Log saved: {log_path}")
    stop_log()
    return final_score


if __name__ == "__main__":
    import sys

    game = sys.argv[1] if len(sys.argv) > 1 else "pentari"
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    scores = []
    for r in range(1, runs + 1):
        score = run_llm_agent(game, run_id=r)
        scores.append(score)

    if len(scores) > 1:
        avg = sum(scores) / len(scores)
        print(f"\nAverage score over {len(scores)} runs: {avg:.2f}")
        print(f"Scores: {scores}")