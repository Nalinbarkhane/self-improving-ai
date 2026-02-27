"""
Logging utility for MC-DML experiments.

Creates timestamped log files in the logs/ directory.
Tees all stdout output to both console and log file automatically.

Usage:
    from logger import start_log, stop_log

    log_path = start_log(game_name="library", agent_type="mc_dml", run_id=1)
    # ... all print() calls now go to both console and log file ...
    stop_log()
"""

import os
import sys
from datetime import datetime

LOGS_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOGS_DIR, exist_ok=True)


class _Tee:
    """Writes to both the original stdout and a log file simultaneously."""

    def __init__(self, log_file):
        self._stdout = sys.stdout
        self._file = log_file

    def write(self, data):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def isatty(self):
        return self._stdout.isatty()


_current_log_file = None


def start_log(game_name: str, agent_type: str, run_id: int = 1) -> str:
    """
    Start logging to a new timestamped file.

    Args:
        game_name:  e.g. "library", "detective"
        agent_type: e.g. "mc_dml", "llm_agent", "reflection_agent"
        run_id:     run number

    Returns:
        Path to the log file being written.
    """
    global _current_log_file

    stop_log()  # close any previously open log

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"{timestamp}_{game_name}_{agent_type}_run{run_id}.log"
    log_path = os.path.join(LOGS_DIR, filename)

    _current_log_file = open(log_path, "w", buffering=1, encoding="utf-8")
    sys.stdout = _Tee(_current_log_file)

    # Write a header to the log file
    print(f"{'='*60}")
    print(f"Log file : {log_path}")
    print(f"Game     : {game_name}")
    print(f"Agent    : {agent_type}")
    print(f"Run      : {run_id}")
    print(f"Started  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    return log_path


def stop_log():
    """Stop logging and restore normal stdout."""
    global _current_log_file

    if _current_log_file is not None:
        print(f"\nLog closed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        # Restore real stdout before closing file
        if isinstance(sys.stdout, _Tee):
            sys.stdout = sys.stdout._stdout
        _current_log_file.close()
        _current_log_file = None
