"""
AgentFlow — the main loop orchestrating Planner → Executor → Verifier → Generator.

Architecture (from the AgentFlow paper):
  For each turn (up to max_turns):
    1. Planner:  decide next sub-goal + tool + context
    2. Executor: run the tool, get result
    3. Verifier: check if STOP or CONTINUE
    4. Update memory
  Generator: produce final answer from memory

The Planner is the module trained by Flow-GRPO.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict

from .config import ModelConfig, AgentConfig
from .memory import Memory
from .planner import Planner, PlannerOutput, WEBSHOP_SYSTEM_PROMPT
from .executor import Executor
from .verifier import Verifier
from .generator import Generator
from .tools.base import BaseTool
from .tools.google_search import GoogleSearchTool
from .tools.wikipedia_search import WikipediaSearchTool
from .tools.python_coder import PythonCoderTool
from .tools.webshop_tool import WebShopEnvWrapper, WebShopSearchTool, WebShopClickTool, WebShopBuyTool


@dataclass
class AgentTrace:
    """Full execution trace for a single query — used for Flow-GRPO training."""
    query: str
    answer: str
    memory: Memory
    # For training: list of (system_prompt, user_prompt, raw_completion) per planner turn
    planner_turns: List[tuple] = field(default_factory=list)
    reward: float = 0.0
    num_turns: int = 0
    stopped_early: bool = False


def _build_tools(config: AgentConfig, webshop_env: Optional[WebShopEnvWrapper] = None):
    """Build the tool registry. Returns (tools_dict, webshop_env_or_None)."""
    tools: Dict[str, BaseTool] = {}
    built_env = None

    if config.webshop_mode:
        built_env = webshop_env or WebShopEnvWrapper()
        tools["webshop_search"] = WebShopSearchTool(built_env)
        tools["webshop_click"]  = WebShopClickTool(built_env)
        tools["webshop_buy"]    = WebShopBuyTool(built_env)
    else:
        tool_classes = {
            "google_search":    GoogleSearchTool,
            "wikipedia_search": WikipediaSearchTool,
            "python_coder":     PythonCoderTool,
        }
        for name in config.tools:
            if name in tool_classes:
                tools[name] = tool_classes[name]()

    return tools, built_env


class AgentFlow:
    """
    Main AgentFlow agent.

    Usage:
        agent = AgentFlow(model_config, agent_config)
        answer = agent.run("What is the capital of France?")
    """

    def __init__(
        self,
        model_config: ModelConfig,
        agent_config: Optional[AgentConfig] = None,
        webshop_env: Optional[WebShopEnvWrapper] = None,
    ):
        self.model_config = model_config
        self.agent_config = agent_config or AgentConfig()
        self.tools, self._webshop_env = _build_tools(self.agent_config, webshop_env)
        self.tool_list = list(self.tools.values())

        self.planner  = Planner(model_config, self.tool_list)
        self.executor = Executor(self.tools)
        self.verifier = Verifier(model_config)
        self.generator = Generator(model_config)

    def run(self, query: str, verbose: bool = False) -> str:
        """Run AgentFlow on a query and return the final answer string."""
        trace = self.run_with_trace(query, verbose=verbose)
        return trace.answer

    def run_with_trace(self, query: str, verbose: bool = False) -> AgentTrace:
        """
        Run AgentFlow and return the full execution trace.
        Used for Flow-GRPO training to collect planner outputs.
        """
        memory = Memory()
        planner_turns = []
        max_turns = self.agent_config.max_turns

        for turn in range(1, max_turns + 1):
            if verbose:
                print(f"\n[Turn {turn}/{max_turns}]")

            # ── 1. Planner ──────────────────────────────────────────────────
            sys_p, user_p, raw, plan = self.planner.plan_raw(query, memory)
            planner_turns.append((sys_p, user_p, raw))

            if verbose:
                print(f"  Sub-goal: {plan.sub_goal}")
                print(f"  Tool:     {plan.tool}({plan.context[:80]}...)")

            # ── 2. Executor ──────────────────────────────────────────────────
            result = self.executor.execute(plan)
            if verbose:
                print(f"  Result:   {result[:200]}...")

            # ── 3. Verifier ──────────────────────────────────────────────────
            status = self.verifier.verify(query, memory, result)
            if verbose:
                print(f"  Status:   {status}")

            # ── 4. Update memory ─────────────────────────────────────────────
            memory.add(
                turn=turn,
                sub_goal=plan.sub_goal,
                tool=plan.tool,
                tool_context=plan.context,
                tool_result=result,
                verification=status,
            )

            if status == "STOP":
                break

        # ── Generator ───────────────────────────────────────────────────────
        answer = self.generator.generate(query, memory)
        if verbose:
            print(f"\n[Answer] {answer}")

        return AgentTrace(
            query=query,
            answer=answer,
            memory=memory,
            planner_turns=planner_turns,
            num_turns=len(memory),
            stopped_early=(status == "STOP" if memory else False),
        )

    def run_webshop_episode(
        self,
        instruction: str,
        env: WebShopEnvWrapper = None,
        verbose: bool = False,
    ) -> float:
        """
        Run a full WebShop episode and return the final reward.

        Uses the agent's internal env (same one the tools are connected to)
        so that tool actions are reflected in reward/done tracking.
        """
        # Always use the agent's internal env (the one tools are wired to)
        agent_env = self._webshop_env
        if agent_env is None:
            # Fallback: if no internal env, try passed-in env
            agent_env = env
        if agent_env is None:
            return 0.0

        initial_obs = agent_env.reset()
        # Tell env what we're looking for so reward scoring works
        if hasattr(agent_env, "set_instruction"):
            agent_env.set_instruction(instruction)
        if verbose:
            print(f"\n[WebShop] Instruction: {instruction}")
            print(f"[WebShop] Initial obs: {initial_obs[:300]}")

        memory = Memory()
        max_turns = self.agent_config.max_turns
        searched = False

        for turn in range(1, max_turns + 1):
            if agent_env.done:
                break

            # Pass instruction + current page observation so planner sees current state
            current_obs = agent_env.current_obs
            augmented_query = (
                f"Shopping Instruction: {instruction}\n\n"
                f"Current Page:\n{current_obs}"
            )

            plan = self.planner.plan(augmented_query, memory,
                                     system_prompt=WEBSHOP_SYSTEM_PROMPT)

            # ── Robust fallbacks for small models that don't follow format ──
            # Turn 1: must search — if context empty, use instruction keywords
            if turn == 1 and plan.tool == "webshop_search" and not plan.context.strip():
                # Extract key words from instruction (skip stop words)
                stop = {"a", "an", "the", "i", "me", "my", "in", "for", "with",
                        "and", "or", "of", "to", "find", "want", "need", "buy",
                        "get", "under", "least", "at", "that", "is", "it"}
                words = [w for w in instruction.lower().split()
                         if w.strip(".,!?$") not in stop and len(w) > 2]
                plan.context = " ".join(words[:6])

            # If model outputs webshop_search with empty context on any turn, fix it
            if plan.tool == "webshop_search" and not plan.context.strip():
                plan.context = instruction[:60]

            # Turn 1 always search if model picked wrong tool
            if turn == 1 and not searched and plan.tool != "webshop_search":
                plan.tool = "webshop_search"
                words = [w for w in instruction.lower().split()
                         if w.strip(".,!?$") not in {"a","an","the","i","me","find",
                         "want","need","buy","get","under","for","with","in"} and len(w) > 2]
                plan.context = " ".join(words[:6])

            if plan.tool == "webshop_search":
                searched = True

            # If stuck on search results page and model isn't clicking — force click top result
            if (searched and turn > 2 and
                    "search results" in current_obs.lower() and
                    plan.tool == "webshop_search"):
                # Try to click the first result instead of searching again
                import re as _re
                m = _re.search(r"\[1\] (.+?) -", current_obs)
                if m:
                    plan.tool = "webshop_click"
                    plan.context = m.group(1).strip()

            result = self.executor.execute(plan)

            # In WebShop mode, "done" = purchase completed; no need for LLM verifier
            status = "STOP" if agent_env.done else "CONTINUE"

            memory.add(
                turn=turn,
                sub_goal=plan.sub_goal,
                tool=plan.tool,
                tool_context=plan.context,
                tool_result=result,
                verification=status,
            )

            if verbose:
                print(f"  [Turn {turn}] {plan.tool}({plan.context[:60]}) → {result[:120]}")

            if agent_env.done:
                break

        reward = agent_env.reward
        if verbose:
            print(f"[WebShop] Final reward: {reward:.3f}")
        return reward
