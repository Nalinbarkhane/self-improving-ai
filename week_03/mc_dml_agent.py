"""
MC-DML Agent - Monte Carlo Planning with Dynamic Memory-guided LLM.

This is the proposed approach from the paper (Section 3).
At each game step, runs MCTS with LLM-guided action selection to choose
the best action, then executes it in the environment.

Usage:
    python mc_dml_agent.py pentari 1
    python mc_dml_agent.py zork1 3
"""

import time
from game_env import GameEnv
from mcts import MCTS
from db import (get_rom_path, create_episode, log_step, finish_episode)
from logger import start_log, stop_log


# Per-game Cpuct values (paper Appendix B)
GAME_CPUCT = {
    "zork1": 50,
    "deephome": 20,
    "ludicorp": 50,
    "pentari": 50,
    "detective": 200,
    "library": 20,
    "balances": 50,
    "temple": 50,
    "ztuu": 50,
}

# Dynamic pruning defaults (paper Appendix B)
DMIN = 10
DMAX = 30
DELTA_D = 20

# Discount factor (paper Appendix B)
GAMMA = 0.95

# Max cross-trial reflections (paper Appendix B)
MAX_REFLECTIONS = 3


def run_mc_dml(game_name, run_id=1, max_steps=200, sim_multiplier=50, verbose=True):
    """
    Run the MC-DML agent on a single game.
    
    At each step:
    1. Get current state, observation, valid actions
    2. Run MCTS search (with LLM prior + cross-trial memory)
    3. Execute the best action
    4. Repeat
    
    Args:
        game_name: Name of the game
        run_id: Run number for averaging
        max_steps: Maximum game steps
        sim_multiplier: Simulations = sim_multiplier * len(valid_actions)
                       Paper uses 50, reduce for faster runs
        verbose: Print progress
    
    Returns:
        final_score: Score achieved
    """
    log_path = start_log(game_name, "mc_dml", run_id)

    rom_path = get_rom_path(game_name)
    env = GameEnv(rom_path)
    cpuct = GAME_CPUCT.get(game_name, 50)
    episode_id = create_episode(game_name, "mc_dml", run_id)

    # Create MCTS instance (persists cross-trial memory across steps)
    mcts = MCTS(env=env, cpuct=cpuct, gamma=GAMMA, max_reflections=MAX_REFLECTIONS)

    if verbose:
        print(f"\n{'='*60}")
        print(f"MC-DML Agent | Game: {game_name} | Run: {run_id}")
        print(f"  Cpuct={cpuct}, gamma={GAMMA}, sims={sim_multiplier}*|A|")
        print(f"  Depth: dmin={DMIN}, dmax={DMAX}, delta={DELTA_D}")
        print(f"{'='*60}")

    # Reset game
    obs = env.reset()
    look, inv = env.get_observation()
    episode_start = time.time()

    if verbose:
        print(f"Initial: {look[:100]}...")
        print(f"{'─'*60}")

    for step in range(max_steps):
        step_start = time.time()

        # Get current state and valid actions
        state = env.get_state()
        valid_actions = env.get_valid_actions()

        if not valid_actions:
            if verbose:
                print(f"  Step {step}: No valid actions. Ending.")
            break

        # Calculate number of simulations (paper: 50 * |A|)
        num_sims = sim_multiplier * len(valid_actions)

        # Run MCTS search
        if verbose:
            print(f"\n  Step {step} | {len(valid_actions)} actions | "
                  f"{num_sims} sims | reflections={len(mcts.cross_trial_memory)}")

        best_action = mcts.search(
            root_state=state,
            root_obs=obs,
            root_look=look,
            root_inv=inv,
            valid_actions=valid_actions,
            num_simulations=num_sims,
            planning_horizon=DMAX,
            dmin=DMIN,
            dmax=DMAX,
            delta_d=DELTA_D,
            verbose=verbose,
        )

        # Execute the action
        env.set_state(state)  # Restore state (MCTS may have changed it)
        obs, reward, done, info = env.step(best_action)
        look, inv = env.get_observation()
        score = env.get_score()

        step_time = time.time() - step_start

        # Log to database
        log_step(
            episode_id=episode_id,
            step_num=step,
            observation=obs[:500],
            look=look[:500],
            inventory=inv[:200],
            action_taken=best_action,
            reward=reward,
            cumulative_score=score,
            valid_actions=valid_actions,
        )

        if verbose:
            reward_str = f" ★ +{reward}" if reward > 0 else ""
            print(f"  >>> Executed: '{best_action}' | "
                  f"score={score}{reward_str} | {step_time:.1f}s")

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
        print(f"  Cross-trial reflections generated: {len(mcts.cross_trial_memory)}")
        for i, ref in enumerate(mcts.cross_trial_memory):
            print(f"    [{i+1}] {ref[:100]}")

    env.close()
    print(f"  Log saved: {log_path}")
    stop_log()
    return final_score


if __name__ == "__main__":
    import sys

    game = sys.argv[1] if len(sys.argv) > 1 else "pentari"
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    sims = int(sys.argv[3]) if len(sys.argv) > 3 else 50

    scores = []
    for r in range(1, runs + 1):
        score = run_mc_dml(game, run_id=r, sim_multiplier=sims)
        scores.append(score)

    print(f"\n{'='*60}")
    if len(scores) > 1:
        avg = sum(scores) / len(scores)
        print(f"MC-DML on {game}: avg={avg:.2f}, scores={scores}")
    else:
        print(f"MC-DML on {game}: score={scores[0]}")
