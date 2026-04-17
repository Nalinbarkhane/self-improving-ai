"""
Planner Module — decides the next sub-goal and tool to use.

Given the original query and the evolving memory, the Planner outputs:
  Sub-goal: <what information to find next>
  Tool:     <tool_name>
  Context:  <input to pass to the tool>

This module is the one trained by Flow-GRPO.
"""
import re
from dataclasses import dataclass
from typing import List, Optional

from .memory import Memory
from .llm_client import make_llm_client
from .config import ModelConfig


SYSTEM_PROMPT = """\
You are the Planner module of an intelligent research agent called AgentFlow.

Your job is to decide the NEXT SINGLE action to take to make progress toward answering a question.
You will be given:
  1. The original question
  2. A history of what has already been searched/found (may be empty on the first turn)
  3. A list of available tools

Respond in EXACTLY this format (no other text):
Sub-goal: <one sentence describing the specific piece of information to find next>
Tool: <exact tool name from the list>
Context: <the exact input string to pass to the tool>

Rules:
- Choose ONE tool per turn
- The Context should be specific and targeted — not too broad
- Don't repeat a search you've already done
- If you have enough information, choose a final synthesis step
""".strip()


WEBSHOP_SYSTEM_PROMPT = """\
You are a shopping agent operating in the WebShop environment.

Your goal is to find and purchase the product that best matches the given instruction.

Always follow this EXACT sequence:
  Step 1 — SEARCH: webshop_search with keywords extracted from the instruction.
  Step 2 — CLICK PRODUCT: webshop_click with the exact product name from search results.
  Step 3 — SELECT ATTRIBUTES: webshop_click with each required attribute value (color, size, material, etc.) shown on the product page. Copy the value EXACTLY as it appears.
  Step 4 — BUY: webshop_buy (only after all required attributes are selected).

Respond in EXACTLY this format — no other text, no explanation:
Sub-goal: <one sentence>
Tool: <webshop_search | webshop_click | webshop_buy>
Context: <query, exact product name, exact attribute value, or empty>

---
EXAMPLE 1 — "I need a red cotton t-shirt in size medium under $20."

Turn 1 (page shows search bar):
Sub-goal: Search for red cotton t-shirt
Tool: webshop_search
Context: red cotton t-shirt medium

Turn 2 (page shows search results with "Classic Cotton T-Shirt - $14.99"):
Sub-goal: Click on the matching product
Tool: webshop_click
Context: Classic Cotton T-Shirt

Turn 3 (page shows product with Color: red | blue | white, Size: small | medium | large):
Sub-goal: Select color red as required
Tool: webshop_click
Context: red

Turn 4 (page shows color selected, size still needed):
Sub-goal: Select size medium as required
Tool: webshop_click
Context: medium

Turn 5 (page shows both color and size selected):
Sub-goal: Purchase the product
Tool: webshop_buy
Context:

---
EXAMPLE 2 — "Find me a silver aluminum adjustable laptop stand."

Turn 1 (page shows search bar):
Sub-goal: Search for aluminum adjustable laptop stand
Tool: webshop_search
Context: aluminum adjustable laptop stand

Turn 2 (page shows "USB-C Laptop Stand - $29.99"):
Sub-goal: Click on the matching product
Tool: webshop_click
Context: USB-C Laptop Stand

Turn 3 (page shows Color: silver | black, Material: aluminum, Style: adjustable):
Sub-goal: Select color silver
Tool: webshop_click
Context: silver

Turn 4 (silver selected, all required attributes done):
Sub-goal: Purchase the laptop stand
Tool: webshop_buy
Context:

---
EXAMPLE 3 — "I want black wireless bluetooth headphones."

Turn 1 (page shows search bar):
Sub-goal: Search for wireless bluetooth headphones
Tool: webshop_search
Context: wireless bluetooth headphones black

Turn 2 (page shows "Wireless Bluetooth Headphones - $59.99"):
Sub-goal: Click on the headphones product
Tool: webshop_click
Context: Wireless Bluetooth Headphones

Turn 3 (page shows Color: black | white | silver):
Sub-goal: Select color black as required
Tool: webshop_click
Context: black

Turn 4 (black selected, all required attributes done):
Sub-goal: Purchase the headphones
Tool: webshop_buy
Context:

---
Key rules:
- Use EXACT attribute values from the page (e.g. "medium" not "Medium", "red" not "Red color")
- NEVER skip attribute selection — always select color, size, material if the instruction mentions them
- If search returns no results, try simpler keywords
- NEVER repeat the same action
""".strip()


USER_TEMPLATE = """\
Question: {query}

Memory (previous turns):
{memory_text}

Available tools:
{tools_desc}

What is the next action?
""".strip()


@dataclass
class PlannerOutput:
    sub_goal: str
    tool: str
    context: str
    raw: str  # raw LLM output (for training)


class Planner:
    def __init__(self, config: ModelConfig, tools: List):
        self.config = config
        self.client = make_llm_client(config)
        self.tools = {t.name: t for t in tools}

    def _tools_desc(self) -> str:
        lines = []
        for name, tool in self.tools.items():
            lines.append(f"- {name}: {tool.description}")
        return "\n".join(lines)

    def plan(self, query: str, memory: Memory, system_prompt: str = None) -> PlannerOutput:
        sys_p = system_prompt or SYSTEM_PROMPT
        user_prompt = USER_TEMPLATE.format(
            query=query,
            memory_text=memory.to_text(),
            tools_desc=self._tools_desc(),
        )
        raw = self.client.generate(sys_p, user_prompt)
        return _parse_plan(raw, list(self.tools.keys()))

    def plan_raw(self, query: str, memory: Memory, system_prompt: str = None) -> tuple:
        """Returns (system_prompt, user_prompt, raw_output) for Flow-GRPO training."""
        sys_p = system_prompt or SYSTEM_PROMPT
        user_prompt = USER_TEMPLATE.format(
            query=query,
            memory_text=memory.to_text(),
            tools_desc=self._tools_desc(),
        )
        raw = self.client.generate(sys_p, user_prompt)
        plan = _parse_plan(raw, list(self.tools.keys()))
        return sys_p, user_prompt, raw, plan


def _parse_plan(raw: str, available_tools: List[str]) -> PlannerOutput:
    """Parse the structured planner output."""
    sub_goal = _extract_field(raw, "Sub-goal")
    tool     = _extract_field(raw, "Tool")
    context  = _extract_field(raw, "Context")

    # Normalize tool name — try to fuzzy-match if exact name not found
    if tool not in available_tools and available_tools:
        tool_lower = tool.lower().strip()
        for t in available_tools:
            if t.lower() in tool_lower or tool_lower in t.lower():
                tool = t
                break
        else:
            # Check raw output for any tool name mention
            for t in available_tools:
                if t.lower() in raw.lower():
                    tool = t
                    break
            else:
                tool = available_tools[0]  # default to first available tool

    # If context is empty, try to extract any useful text from raw output
    # (handles small models that don't follow format perfectly)
    if not context.strip() and raw.strip():
        # Look for search[...] or click[...] patterns in raw output
        m = re.search(r"(?:search|click)\[([^\]]+)\]", raw, re.IGNORECASE)
        if m:
            context = m.group(1).strip()
        else:
            # Use last non-empty line that isn't a tool/sub-goal line
            lines = [l.strip() for l in raw.splitlines()
                     if l.strip() and not any(l.strip().lower().startswith(p)
                     for p in ["sub-goal:", "tool:", "context:", "sub_goal:"])]
            if lines:
                context = lines[-1][:100]

    return PlannerOutput(
        sub_goal=sub_goal or "Find relevant information.",
        tool=tool,
        context=context or "",
        raw=raw,
    )


def _extract_field(text: str, field: str) -> str:
    """Extract a field value from 'Field: value' format."""
    pattern = rf"^{field}:\s*(.+?)$"
    match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""
