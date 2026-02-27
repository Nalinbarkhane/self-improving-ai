"""
Reflection Agent Baseline

From the paper (Section 4.1, Baseline 8):
"We allow the LLM to perform reflection, which is then used to guide its
interactions with the environment in the next round."

From Appendix B:
"The LLM plays multiple rounds of the game, generating reflections at
the end of each round, which are then used as input for the next round.
In our experiments, we limit the number of reflections to 3."
"""

import random
import time
from game_env import GameEnv
from llm_client import pick_action, generate_reflection
from db import (get_rom_path, create_episode, log_step,
                finish_episode, save_reflection, get_reflections)
from logger import start_log, stop_log


def build_trajectory_text(trajectory, max_entries=30):
    """Build a text summary of the trajectory for reflection."""
    recent = trajectory[-max_entries:]
    lines = []
    for i, (obs, action, reward, score) in enumerate(recent):
        lines.append(f"[Step {i}] Obs: {obs[:150]}")
        lines.append(f"[Action] {action} -> reward={reward}, score={score}")
    return "\n".join(lines)


def run_single_round(game_name, run_id, round_num, reflections, max_steps=500, verbose=True):
    """
    Run a single round of the Reflection agent.
    
    Args:
        game_name: Name of the game
        run_id: Run number
        round_num: Which reflection round (0-indexed)
        reflections: List of reflection strings from previous rounds
        max_steps: Maximum steps
        verbose: Print progress
    
    Returns:
        (final_score, trajectory_for_reflection, episode_id)
    """
    rom_path = get_rom_path(game_name)
    env = GameEnv(rom_path)
    episode_id = create_episode(game_name, "reflection_agent", run_id)

    if verbose:
        print(f"\n  Round {round_num + 1} | Reflections available: {len(reflections)}")

    obs = env.reset()
    look, inv = env.get_observation()

    trajectory = []           # for LLM context: (obs, action)
    full_trajectory = []      # for reflection: (obs, action, reward, score)
    repeat_count = 0
    last_action = None
    last_obs = None

    for step in range(max_steps):
        valid_actions = env.get_valid_actions()

        if not valid_actions:
            break

        # Ask LLM with reflections included
        action = pick_action(
            observation=obs,
            look=look,
            inventory=inv,
            valid_actions=valid_actions,
            trajectory=trajectory,
            reflections=reflections if reflections else None,
        )

        if action is None:
            action = random.choice(valid_actions)

        # Repeated action detection
        if action == last_action and obs == last_obs:
            repeat_count += 1
        else:
            repeat_count = 0

        if repeat_count >= 5:
            action = random.choice(valid_actions)
            repeat_count = 0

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
        full_trajectory.append((obs[:150], action, reward, score))

        if verbose and reward != 0:
            print(f"    Step {step}: '{action}' -> reward={reward}, score={score}")

        if done:
            if verbose:
                print(f"    Game over at step {step}. Score: {score}")
            break

        # time.sleep(0.1)

    final_score = env.get_score()
    max_score = env.get_max_score()
    finish_episode(episode_id, env.total_reward, final_score, step + 1, max_score)

    if verbose:
        print(f"    Round result: score={final_score}/{max_score} in {step+1} steps")

    env.close()
    return final_score, full_trajectory, episode_id


def run_reflection_agent(game_name, run_id=1, num_rounds=4, max_steps=500, verbose=True):
    """
    Run the Reflection Agent baseline on a single game.
    
    Plays multiple rounds. After each round, generates a reflection
    on the trajectory. Reflections are passed to the LLM in subsequent rounds.
    Max 3 reflections kept (as per paper).
    
    Args:
        game_name: Name of the game
        run_id: Run number
        num_rounds: Number of rounds to play (paper uses ~4)
        max_steps: Max steps per round
        verbose: Print progress
    
    Returns:
        best_score: Best score achieved across all rounds
    """
    log_path = start_log(game_name, "reflection_agent", run_id)

    if verbose:
        print(f"\n{'='*60}")
        print(f"Reflection Agent | Game: {game_name} | Run: {run_id}")
        print(f"{'='*60}")

    reflections = []
    best_score = 0

    for round_num in range(num_rounds):
        score, full_trajectory, episode_id = run_single_round(
            game_name=game_name,
            run_id=run_id,
            round_num=round_num,
            reflections=reflections,
            max_steps=max_steps,
            verbose=verbose,
        )

        best_score = max(best_score, score)

        # Generate reflection on this round's trajectory
        traj_text = build_trajectory_text(full_trajectory)
        reflection = generate_reflection(traj_text)

        if verbose:
            print(f"    Reflection: {reflection[:100]}...")

        # Save to database
        save_reflection(game_name, episode_id, round_num, traj_text[:2000], reflection)

        # Keep only last 3 reflections (as per paper)
        reflections.append(reflection)
        if len(reflections) > 3:
            reflections = reflections[-3:]

    if verbose:
        print(f"\nBest score across {num_rounds} rounds: {best_score}")

    print(f"  Log saved: {log_path}")
    stop_log()
    return best_score


if __name__ == "__main__":
    import sys

    game = sys.argv[1] if len(sys.argv) > 1 else "pentari"
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    scores = []
    for r in range(1, runs + 1):
        score = run_reflection_agent(game, run_id=r)
        scores.append(score)

    if len(scores) > 1:
        avg = sum(scores) / len(scores)
        print(f"\nAverage score over {len(scores)} runs: {avg:.2f}")
        print(f"Scores: {scores}")