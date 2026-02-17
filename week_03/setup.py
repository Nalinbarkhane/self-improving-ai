"""
Step 1: Setup script for MC-DML Baseline Replication
- Creates SQLite database with proper schema
- Downloads Jericho game ROMs
- Verifies games load correctly
"""

import sqlite3
import os
import jericho

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "mc_dml.db")

# The 9 games used in the paper (Table 6, Appendix A)
GAME_META = {
    "zork1":     {"max_score": 350, "walkthrough_len": 396, "avg_actions": 15.96, "difficulty": "hard"},
    "deephome":  {"max_score": 300, "walkthrough_len": 327, "avg_actions": 19.47, "difficulty": "hard"},
    "ludicorp":  {"max_score": 150, "walkthrough_len": 364, "avg_actions": 14.52, "difficulty": "hard"},
    "pentari":   {"max_score": 70,  "walkthrough_len": 49,  "avg_actions": 5.16,  "difficulty": "possible"},
    "detective": {"max_score": 360, "walkthrough_len": 51,  "avg_actions": 7.16,  "difficulty": "possible"},
    "library":   {"max_score": 30,  "walkthrough_len": 52,  "avg_actions": 7.73,  "difficulty": "possible"},
    "balances":  {"max_score": 50,  "walkthrough_len": 122, "avg_actions": 23.18, "difficulty": "possible"},
    "temple":    {"max_score": 35,  "walkthrough_len": 182, "avg_actions": 15.25, "difficulty": "possible"},
    "ztuu":      {"max_score": 100, "walkthrough_len": 84,  "avg_actions": 33.96, "difficulty": "possible"},
}


def create_database():
    """Create SQLite database with all required tables."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Games metadata table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS games (
            game_name TEXT PRIMARY KEY,
            max_score INTEGER,
            walkthrough_length INTEGER,
            avg_actions_per_step REAL,
            difficulty TEXT,
            rom_path TEXT
        )
    """)

    # Episodes table - one row per game playthrough
    cur.execute("""
        CREATE TABLE IF NOT EXISTS episodes (
            episode_id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_name TEXT NOT NULL,
            agent_type TEXT NOT NULL,  -- 'llm_agent' or 'reflection_agent'
            run_id INTEGER NOT NULL,   -- for averaging over 3 runs
            total_reward INTEGER DEFAULT 0,
            final_score INTEGER DEFAULT 0,
            num_steps INTEGER DEFAULT 0,
            max_score INTEGER DEFAULT 0,
            started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            finished_at TIMESTAMP,
            FOREIGN KEY (game_name) REFERENCES games(game_name)
        )
    """)

    # Steps table - one row per game step
    cur.execute("""
        CREATE TABLE IF NOT EXISTS steps (
            step_id INTEGER PRIMARY KEY AUTOINCREMENT,
            episode_id INTEGER NOT NULL,
            step_num INTEGER NOT NULL,
            observation TEXT,
            look TEXT,
            inventory TEXT,
            action_taken TEXT,
            reward INTEGER DEFAULT 0,
            cumulative_score INTEGER DEFAULT 0,
            valid_actions TEXT,  -- JSON list of valid actions
            num_valid_actions INTEGER DEFAULT 0,
            FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
        )
    """)

    # Reflections table - for the Reflection agent baseline
    cur.execute("""
        CREATE TABLE IF NOT EXISTS reflections (
            reflection_id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_name TEXT NOT NULL,
            episode_id INTEGER NOT NULL,
            round_num INTEGER NOT NULL,
            trajectory_summary TEXT,
            reflection_text TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (episode_id) REFERENCES episodes(episode_id)
        )
    """)

    conn.commit()
    conn.close()
    print(f"[OK] Database created at {DB_PATH}")


def find_roms_dir():
    """
    Find game ROMs. Jericho bundles ROMs inside the installed package.
    Falls back to a local 'roms/' directory if needed.
    """
    # Option 1: ROMs bundled inside the jericho package
    import importlib.resources
    jericho_dir = os.path.dirname(jericho.__file__)
    bundled = os.path.join(jericho_dir, "roms")
    if os.path.isdir(bundled):
        print(f"[OK] Found ROMs in jericho package: {bundled}")
        return bundled

    # Option 2: Check for local roms/ directory
    local_roms = os.path.join(os.path.dirname(__file__), "roms")
    if os.path.isdir(local_roms):
        print(f"[OK] Found local ROMs directory: {local_roms}")
        return local_roms

    # Option 3: Download them
    print("  ROMs not found in jericho package or locally.")
    print("  Downloading from Jericho GitHub...")
    os.makedirs(local_roms, exist_ok=True)

    import urllib.request
    import zipfile

    # Try multiple known URLs
    urls = [
        "https://github.com/microsoft/jericho/releases/download/v3.0.0/roms.zip",
        "https://github.com/microsoft/jericho/raw/refs/heads/master/jericho/roms.zip",
    ]

    for url in urls:
        try:
            zip_path = os.path.join(local_roms, "roms.zip")
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(local_roms)
            os.remove(zip_path)
            print(f"[OK] Downloaded ROMs to {local_roms}")
            return local_roms
        except Exception as e:
            print(f"  URL {url} failed: {e}")
            continue

    print("[ERROR] Could not find or download ROMs.")
    print("  Please manually download ROM files (.z5/.z8/.z3) and place them in a 'roms/' folder.")
    print("  You can find them at: https://github.com/microsoft/jericho")
    return local_roms


def find_rom(roms_dir, game_name):
    """Find the ROM file for a given game name."""
    # Jericho ROM filenames vary in extension (.z5, .z8, .z3, .dat)
    for ext in [".z5", ".z8", ".z3", ".z6", ".dat"]:
        path = os.path.join(roms_dir, game_name + ext)
        if os.path.exists(path):
            return path
    # Try searching all files for a match
    for f in os.listdir(roms_dir):
        if f.lower().startswith(game_name.lower()):
            return os.path.join(roms_dir, f)
    return None


def populate_game_metadata():
    """Find ROMs and insert game metadata into the database."""
    roms_dir = find_roms_dir()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    for game_name, meta in GAME_META.items():
        rom_path = find_rom(roms_dir, game_name)
        if rom_path is None:
            print(f"  [WARN] ROM not found for {game_name}")
        cur.execute("""
            INSERT OR REPLACE INTO games (game_name, max_score, walkthrough_length,
                                          avg_actions_per_step, difficulty, rom_path)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (game_name, meta["max_score"], meta["walkthrough_len"],
              meta["avg_actions"], meta["difficulty"], rom_path))

    conn.commit()
    conn.close()
    print(f"[OK] Inserted metadata for {len(GAME_META)} games")


def verify_games():
    """Verify each game ROM loads and we can get valid actions."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT game_name, rom_path FROM games")
    games = cur.fetchall()
    conn.close()

    print("\nVerifying games:")
    print("-" * 60)
    for game_name, rom_path in games:
        try:
            env = jericho.FrotzEnv(rom_path)
            obs, info = env.reset()
            valid_actions = env.get_valid_actions()
            score = env.get_score()
            print(f"  {game_name:12s} | actions: {len(valid_actions):3d} | "
                  f"score: {score:3d} | obs: {obs[:60]}...")
            env.close()
        except Exception as e:
            print(f"  {game_name:12s} | ERROR: {e}")

    print("-" * 60)
    print("Setup complete! You're ready to run the baselines.")


if __name__ == "__main__":
    print("=" * 60)
    print("MC-DML Baseline Replication - Setup")
    print("=" * 60)

    print("\n1. Creating database...")
    create_database()

    print("\n2. Populating game metadata...")
    populate_game_metadata()

    print("\n3. Verifying game ROMs...")
    verify_games()