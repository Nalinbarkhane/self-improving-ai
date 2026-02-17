"""
Main runner script for MC-DML Baseline Replication.

Runs both baseline agents (LLM Agent and Reflection Agent) across
the 9 Jericho benchmark games and reports results.

Usage:
    # Run all games with both agents (3 runs each)
    python run_baselines.py

    # Run a specific game
    python run_baselines.py --game pentari

    # Run only LLM agent
    python run_baselines.py --agent llm

    # Run only Reflection agent
    python run_baselines.py --agent reflection

    # Quick test on one game, one run
    python run_baselines.py --game pentari --runs 1 --agent llm
"""

import argparse
import sqlite3
from db import DB_PATH, get_episode_results
from llm_agent import run_llm_agent
from reflection_agent import run_reflection_agent


# Paper's reported baseline scores (Table 2)
PAPER_SCORES = {
    "llm_agent": {
        "zork1": 0, "deephome": 1, "ludicorp": 4, "pentari": 5,
        "detective": 30, "library": 6, "balances": 10, "temple": 8, "ztuu": 0,
    },
    "reflection_agent": {
        "zork1": 5, "deephome": 1, "ludicorp": 4, "pentari": 5,
        "detective": 30, "library": 6, "balances": 10, "temple": 8, "ztuu": 5,
    },
}

# All 9 games from the paper
ALL_GAMES = ["zork1", "deephome", "ludicorp", "pentari", "detective",
             "library", "balances", "temple", "ztuu"]

# Shorter games for quick testing
QUICK_GAMES = ["pentari", "detective", "library", "temple", "balances"]


def run_all(games, agents, num_runs, max_steps):
    """Run specified agents on specified games."""
    results = {}

    for game in games:
        results[game] = {}

        if "llm" in agents:
            print(f"\n{'#'*60}")
            print(f"# Running LLM Agent on {game}")
            print(f"{'#'*60}")
            scores = []
            for r in range(1, num_runs + 1):
                score = run_llm_agent(game, run_id=r, max_steps=max_steps)
                scores.append(score)
            avg = sum(scores) / len(scores)
            results[game]["llm_agent"] = {"scores": scores, "avg": avg}

        if "reflection" in agents:
            print(f"\n{'#'*60}")
            print(f"# Running Reflection Agent on {game}")
            print(f"{'#'*60}")
            scores = []
            for r in range(1, num_runs + 1):
                score = run_reflection_agent(game, run_id=r, max_steps=max_steps)
                scores.append(score)
            avg = sum(scores) / len(scores)
            results[game]["reflection_agent"] = {"scores": scores, "avg": avg}

    return results


def print_results_table(results):
    """Print results in a table format matching the paper."""
    print(f"\n{'='*80}")
    print("RESULTS SUMMARY")
    print(f"{'='*80}")

    header = f"{'Game':<12}"
    agents_present = set()
    for game_results in results.values():
        agents_present.update(game_results.keys())
    agents_present = sorted(agents_present)

    for agent in agents_present:
        header += f" | {agent:<20} | Paper"
    print(header)
    print("-" * 80)

    for game in results:
        row = f"{game:<12}"
        for agent in agents_present:
            if agent in results[game]:
                data = results[game][agent]
                avg = data["avg"]
                paper = PAPER_SCORES.get(agent, {}).get(game, "N/A")
                row += f" | {avg:>6.1f} (±{max(data['scores'])-min(data['scores']):>4.1f}) | {paper:>5}"
            else:
                row += f" | {'N/A':>20} | {'N/A':>5}"
        print(row)

    print(f"{'='*80}")


def print_db_summary():
    """Print a summary of all results stored in the database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("""
        SELECT game_name, agent_type,
               COUNT(*) as num_episodes,
               AVG(final_score) as avg_score,
               MAX(final_score) as max_score,
               MIN(final_score) as min_score,
               AVG(num_steps) as avg_steps
        FROM episodes
        WHERE finished_at IS NOT NULL
        GROUP BY game_name, agent_type
        ORDER BY game_name, agent_type
    """)

    rows = cur.fetchall()
    conn.close()

    if not rows:
        print("No results in database yet.")
        return

    print(f"\n{'='*80}")
    print("DATABASE SUMMARY (all completed episodes)")
    print(f"{'='*80}")
    print(f"{'Game':<12} {'Agent':<20} {'Runs':>5} {'Avg':>7} {'Min':>5} {'Max':>5} {'Avg Steps':>10}")
    print("-" * 80)

    for row in rows:
        print(f"{row['game_name']:<12} {row['agent_type']:<20} "
              f"{row['num_episodes']:>5} {row['avg_score']:>7.1f} "
              f"{row['min_score']:>5} {row['max_score']:>5} "
              f"{row['avg_steps']:>10.0f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MC-DML baselines")
    parser.add_argument("--game", type=str, default=None,
                        help="Specific game to run (default: all quick games)")
    parser.add_argument("--all-games", action="store_true",
                        help="Run all 9 games (default: 5 quick games)")
    parser.add_argument("--agent", type=str, default="both",
                        choices=["llm", "reflection", "both"],
                        help="Which agent to run")
    parser.add_argument("--runs", type=int, default=3,
                        help="Number of runs per game (default: 3)")
    parser.add_argument("--max-steps", type=int, default=500,
                        help="Max steps per episode (default: 500)")
    parser.add_argument("--summary", action="store_true",
                        help="Just print database summary, don't run agents")

    args = parser.parse_args()

    if args.summary:
        print_db_summary()
        exit(0)

    # Determine which games to run
    if args.game:
        games = [args.game]
    elif args.all_games:
        games = ALL_GAMES
    else:
        games = QUICK_GAMES

    # Determine which agents to run
    if args.agent == "both":
        agents = ["llm", "reflection"]
    else:
        agents = [args.agent]

    print(f"Games: {games}")
    print(f"Agents: {agents}")
    print(f"Runs per game: {args.runs}")
    print(f"Max steps: {args.max_steps}")

    results = run_all(games, agents, args.runs, args.max_steps)
    print_results_table(results)
    print_db_summary()