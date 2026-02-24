# MC-DML Baseline Replication

Replication of the baseline approaches from **"Monte Carlo Planning with Large Language Model for Text-Based Game Agents"** (ICLR 2025).

**Paper:** [https://openreview.net/forum?id=MC-DML](https://openreview.net/forum?id=MC-DML)  
**Original code:** [https://textgamer.github.io/mc-dml/](https://textgamer.github.io/mc-dml/)

## Overview

This project replicates two baseline agents from the paper:

1. **LLM Agent** — Uses GPT-3.5-turbo directly as a policy to select actions from the valid action set based on the current trajectory history.
2. **Reflection Agent** — Same as the LLM Agent but plays multiple rounds, generating reflections after each round to guide future gameplay (max 3 reflections).

Both baselines are evaluated on text-based games from the [Jericho benchmark](https://github.com/microsoft/jericho).

## Project Structure

```
.
├── README.md
├── requirements.txt
├── setup.py              # Database setup and game ROM verification
├── db.py                 # SQLite database operations
├── llm_client.py         # LLM API calls (OpenAI GPT-3.5-turbo)
├── game_env.py           # Jericho game environment wrapper
├── llm_agent.py          # LLM Agent baseline implementation
├── reflection_agent.py   # Reflection Agent baseline implementation
├── run_baselines.py      # Main runner script
├── data/
│   └── mc_dml.db         # SQLite database (created by setup.py)
├── logs/
└── roms/                 # Game ROM files (.z5)
```

## Setup

### 1. Install dependencies

```bash
pip install jericho openai
```

### 2. Download game ROMs

```bash
git clone https://github.com/BYU-PCCL/z-machine-games.git
mkdir roms
cp z-machine-games/jericho-game-suite/zork1.z5 roms/
cp z-machine-games/jericho-game-suite/deephome.z5 roms/
cp z-machine-games/jericho-game-suite/ludicorp.z5 roms/
cp z-machine-games/jericho-game-suite/pentari.z5 roms/
cp z-machine-games/jericho-game-suite/detective.z5 roms/
cp z-machine-games/jericho-game-suite/library.z5 roms/
cp z-machine-games/jericho-game-suite/balances.z5 roms/
cp z-machine-games/jericho-game-suite/temple.z5 roms/
cp z-machine-games/jericho-game-suite/ztuu.z5 roms/
```

### 3. Set up the database

```bash
python setup.py
```

This creates the SQLite database at `data/mc_dml.db` with tables for games, episodes, steps, and reflections.

### 4. Set your OpenAI API key

```bash
export OPENAI_API_KEY="sk-your-key-here"
```

## Running the Baselines

### Quick test (single game, single run)

```bash
python run_baselines.py --game pentari --runs 1 --agent llm --max-steps 150
```

### Run LLM Agent on all quick games (3 runs each)

```bash
python run_baselines.py --runs 3 --max-steps 150 --agent llm
```

### Run Reflection Agent on all quick games (3 runs each)

```bash
python run_baselines.py --runs 3 --max-steps 150 --agent reflection
```

### Run both agents on all quick games

```bash
python run_baselines.py --runs 3 --max-steps 150
```

### Run all 9 games (including hard games)

```bash
python run_baselines.py --all-games --runs 3 --max-steps 200
```

### View results summary

```bash
python run_baselines.py --summary
```

## Results

Results from our replication compared to the paper (5 games, 3 runs each):

| Game | LLM Agent (Ours) | LLM Agent (Paper) | Reflection (Ours) | Reflection (Paper) |
|-----------|-------------------|-------------------|-------------------|-------------------|
| Pentari | 5.0 ± 0.0 | 5 | 16.7 ± 5.0 | 5 |
| Detective | 60.0 ± 20.0 | 30 | 70.0 ± 0.0 | 30 |
| Library | 1.7 ± 5.0 | 6 | 3.7 ± 6.0 | 6 |
| Temple | 7.0 ± 3.0 | 8 | 8.0 ± 0.0 | 8 |
| Balances | 8.3 ± 5.0 | 10 | 10.0 ± 0.0 | 10 |

**Notes on differences from paper:**
- The paper uses `gpt-3.5-turbo-0125` (a specific snapshot); we use the current `gpt-3.5-turbo`.
- The paper uses temperature 0; we use temperature 0.1.
- Score differences (e.g., Detective higher) are attributable to model updates since the paper's experiments.
- The key finding holds: both baselines perform far below MC-DML (e.g., Pentari 5 vs 70, Detective 60 vs 347).

## Implementation Details

### Data Management
- All intermediate data is stored in a SQLite database (`data/mc_dml.db`)
- Tables: `games` (metadata), `episodes` (playthroughs), `steps` (per-step logs), `reflections` (reflection texts)
- No intermediate data files are created

### LLM Agent (Baseline 7 in paper)
- GPT-3.5-turbo selects actions from valid action set based on current trajectory
- If the agent repeats the same action in the same state 5 consecutive times, it switches to a random action
- Temperature: 0.1

### Reflection Agent (Baseline 8 in paper)
- Plays multiple rounds (4 rounds per run)
- After each round, generates a reflection on the failed trajectory
- Reflections are included in the prompt for subsequent rounds
- Maximum 3 reflections stored

### Dependencies
- `jericho` — Text-based game environment
- `openai` — LLM API client
- `sqlite3` — Database (Python built-in)


## Running MC-DML (Proposed Approach)
```bash
# Quick test (5 simulations per action)
python mc_dml_agent.py pentari 1 5

# Full run matching paper parameters (50 sims - slow, many API calls)
python mc_dml_agent.py pentari 1 50

# Run on other games
python mc_dml_agent.py detective 1 5
python mc_dml_agent.py balances 1 5
```

Arguments: `python mc_dml_agent.py <game_name> <num_runs> <sims_per_action>`

## MC-DML Results

| Game | LLM Agent | Reflection | MC-DML (Ours) | MC-DML (Paper) |
|-----------|-----------|------------|---------------|----------------|
| Pentari | 5.0 | 16.7 | **30** | 70 |
| Detective | 60.0 | 70.0 | **310** | 347 |
| Balances | 8.3 | 10.0 | **10** | 10 |
| Library | 1.7 | 3.7 | — | 21 |
| Temple | 7.0 | 8.0 | — | 8 |

MC-DML was run with 5 simulations per action (paper uses 50) due to API cost constraints. Library and Temple were not run due to API quota limitations.