"""
Database helper module for MC-DML baseline replication.
All intermediate data goes through SQLite as required by assignment.
"""

import sqlite3
import json
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "mc_dml.db")


def get_conn():
    """Get a database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_rom_path(game_name):
    """Look up ROM path for a game from the database."""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT rom_path FROM games WHERE game_name = ?", (game_name,))
    row = cur.fetchone()
    conn.close()
    if row is None:
        raise ValueError(f"Game '{game_name}' not found in database. Run setup.py first.")
    return row["rom_path"]


def create_episode(game_name, agent_type, run_id):
    """Create a new episode record and return its ID."""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO episodes (game_name, agent_type, run_id)
        VALUES (?, ?, ?)
    """, (game_name, agent_type, run_id))
    episode_id = cur.lastrowid
    conn.commit()
    conn.close()
    return episode_id


def log_step(episode_id, step_num, observation, look, inventory,
             action_taken, reward, cumulative_score, valid_actions):
    """Log a single game step to the database."""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO steps (episode_id, step_num, observation, look, inventory,
                          action_taken, reward, cumulative_score, valid_actions,
                          num_valid_actions)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (episode_id, step_num, observation, look, inventory,
          action_taken, reward, cumulative_score,
          json.dumps(valid_actions), len(valid_actions)))
    conn.commit()
    conn.close()


def finish_episode(episode_id, total_reward, final_score, num_steps, max_score):
    """Update episode record when game ends."""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        UPDATE episodes
        SET total_reward = ?, final_score = ?, num_steps = ?,
            max_score = ?, finished_at = ?
        WHERE episode_id = ?
    """, (total_reward, final_score, num_steps, max_score,
          datetime.now().isoformat(), episode_id))
    conn.commit()
    conn.close()


def save_reflection(game_name, episode_id, round_num, trajectory_summary, reflection_text):
    """Save a reflection to the database."""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO reflections (game_name, episode_id, round_num,
                                trajectory_summary, reflection_text)
        VALUES (?, ?, ?, ?, ?)
    """, (game_name, episode_id, round_num, trajectory_summary, reflection_text))
    conn.commit()
    conn.close()


def get_reflections(game_name, max_reflections=3):
    """Retrieve the most recent reflections for a game."""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT reflection_text FROM reflections
        WHERE game_name = ?
        ORDER BY created_at DESC
        LIMIT ?
    """, (game_name, max_reflections))
    rows = cur.fetchall()
    conn.close()
    return [row["reflection_text"] for row in rows]


def get_episode_results(game_name=None, agent_type=None):
    """Retrieve episode results for reporting."""
    conn = get_conn()
    cur = conn.cursor()
    query = "SELECT * FROM episodes WHERE 1=1"
    params = []
    if game_name:
        query += " AND game_name = ?"
        params.append(game_name)
    if agent_type:
        query += " AND agent_type = ?"
        params.append(agent_type)
    query += " ORDER BY game_name, run_id"
    cur.execute(query, params)
    rows = cur.fetchall()
    conn.close()
    return [dict(row) for row in rows]