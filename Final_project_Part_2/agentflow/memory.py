"""
Evolving memory structure for AgentFlow.
Each turn adds a MemoryEntry capturing what was done and what was learned.
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class MemoryEntry:
    turn: int
    sub_goal: str
    tool: str
    tool_context: str
    tool_result: str
    verification: str  # "CONTINUE" or "STOP"

    def to_text(self) -> str:
        result_snippet = self.tool_result[:600] + "..." if len(self.tool_result) > 600 else self.tool_result
        return (
            f"[Turn {self.turn}]\n"
            f"  Sub-goal: {self.sub_goal}\n"
            f"  Tool:     {self.tool}({self.tool_context})\n"
            f"  Result:   {result_snippet}\n"
            f"  Status:   {self.verification}"
        )


class Memory:
    """Tracks the full sequence of (plan, result, verification) tuples."""

    def __init__(self):
        self.entries: List[MemoryEntry] = []

    def add(
        self,
        turn: int,
        sub_goal: str,
        tool: str,
        tool_context: str,
        tool_result: str,
        verification: str,
    ) -> None:
        self.entries.append(
            MemoryEntry(turn, sub_goal, tool, tool_context, tool_result, verification)
        )

    def to_text(self, max_result_chars: int = 1200) -> str:
        """Render memory as text, truncating each tool result to avoid context overflow."""
        if not self.entries:
            return "No previous steps."
        parts = []
        for e in self.entries:
            result = e.tool_result
            if len(result) > max_result_chars:
                result = result[:max_result_chars] + "... [truncated]"
            parts.append(
                f"[Turn {e.turn}]\n"
                f"  Sub-goal: {e.sub_goal}\n"
                f"  Tool:     {e.tool}({e.tool_context})\n"
                f"  Result:   {result}\n"
                f"  Status:   {e.verification}"
            )
        return "\n\n".join(parts)

    def get_all_results(self) -> str:
        """Return all tool results concatenated for the Generator."""
        if not self.entries:
            return ""
        parts = []
        for e in self.entries:
            parts.append(f"From {e.tool}({e.tool_context}):\n{e.tool_result}")
        return "\n\n".join(parts)

    def last_result(self) -> str:
        if not self.entries:
            return ""
        return self.entries[-1].tool_result

    def __len__(self) -> int:
        return len(self.entries)

    def __repr__(self) -> str:
        return f"Memory(turns={len(self.entries)})"
