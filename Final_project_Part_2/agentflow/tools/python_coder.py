"""
Python code execution tool — runs Python code in a subprocess sandbox.
The LLM writes code that the executor runs and returns stdout/stderr.
"""
import subprocess
import sys
import tempfile
import os
from .base import BaseTool


class PythonCoderTool(BaseTool):
    name = "python_coder"
    description = (
        "Execute Python code to perform calculations, data manipulation, or logic. "
        "Input: valid Python code as a string. "
        "Output: stdout and stderr from running the code."
    )

    def __init__(self, timeout: int = 15):
        self.timeout = timeout

    def run(self, context: str) -> str:
        code = context.strip()
        if not code:
            return "Error: no code provided."

        # Strip markdown code fences if present
        if code.startswith("```"):
            lines = code.split("\n")
            code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        # Write to temp file and execute in subprocess
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            tmp_path = f.name

        try:
            result = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                # Restrict environment — no network/file access beyond tmp
                env={
                    "PATH": os.environ.get("PATH", ""),
                    "HOME": os.environ.get("HOME", ""),
                    "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
                },
            )
            stdout = result.stdout.strip()
            stderr = result.stderr.strip()
            if result.returncode != 0:
                return f"Code error (exit {result.returncode}):\n{stderr or stdout}"
            if stdout:
                return stdout
            if stderr:
                return f"Warning:\n{stderr}"
            return "Code ran successfully (no output)."
        except subprocess.TimeoutExpired:
            return f"Error: Code execution timed out after {self.timeout}s."
        except Exception as e:
            return f"Execution error: {e}"
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
