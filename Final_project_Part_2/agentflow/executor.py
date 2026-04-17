"""
Executor Module — dispatches the Planner's chosen tool and returns the result.

Deterministic: no LLM calls. Just runs the tool and handles errors.
"""
from typing import Dict
from .tools.base import BaseTool
from .planner import PlannerOutput


class Executor:
    def __init__(self, tools: Dict[str, BaseTool]):
        self.tools = tools

    def execute(self, plan: PlannerOutput) -> str:
        """Run the tool specified in the plan and return the result string."""
        tool_name = plan.tool
        context   = plan.context

        if tool_name not in self.tools:
            available = ", ".join(self.tools.keys())
            return f"Error: unknown tool '{tool_name}'. Available: {available}"

        tool = self.tools[tool_name]
        try:
            result = tool.run(context)
            return result or "(tool returned no output)"
        except Exception as e:
            return f"Tool '{tool_name}' raised an error: {type(e).__name__}: {e}"
