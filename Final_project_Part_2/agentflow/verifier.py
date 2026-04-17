"""
Verifier Module — checks if we have enough information to answer the question.

Outputs either:
  CONTINUE — need more information, keep searching
  STOP     — we have enough to generate a final answer
"""
import re
from .memory import Memory
from .llm_client import make_llm_client
from .config import ModelConfig


SYSTEM_PROMPT = """\
You are the Verifier module of an intelligent research agent called AgentFlow.

Your job is to determine whether enough information has been gathered to answer the original question.

Output EXACTLY one of:
  CONTINUE — if more research is needed
  STOP     — if the gathered information is sufficient to answer the question

Be decisive. If the information gathered seems sufficient, output STOP. \
If critical information is still missing, output CONTINUE.
""".strip()


USER_TEMPLATE = """\
Original question: {query}

Information gathered so far:
{memory_text}

Latest result:
{latest_result}

Is the information sufficient to answer the question? Output CONTINUE or STOP.
""".strip()


class Verifier:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.client = make_llm_client(config)

    def verify(self, query: str, memory: Memory, latest_result: str) -> str:
        """Returns 'CONTINUE' or 'STOP'."""
        user_prompt = USER_TEMPLATE.format(
            query=query,
            memory_text=memory.to_text(),
            latest_result=latest_result[:1000],
        )
        raw = self.client.generate(SYSTEM_PROMPT, user_prompt)
        return _parse_verdict(raw)


def _parse_verdict(raw: str) -> str:
    """Extract CONTINUE or STOP from LLM output."""
    text = raw.strip().upper()
    if "STOP" in text:
        return "STOP"
    if "CONTINUE" in text:
        return "CONTINUE"
    # Default: if uncertain and we have some info, lean toward STOP
    return "CONTINUE"
