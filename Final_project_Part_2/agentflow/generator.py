"""
Generator Module — produces the final answer from the accumulated memory.

Called once the Verifier outputs STOP.
"""
from .memory import Memory
from .llm_client import make_llm_client
from .config import ModelConfig


SYSTEM_PROMPT = """\
You are the Generator module of an intelligent research agent called AgentFlow.

You will receive:
  1. The original question
  2. Research notes gathered by the agent over multiple steps

Your task is to produce the final answer to the question.
Rules:
- Answer in as few words as possible (1-5 words for factual questions)
- Do NOT explain or justify — just give the answer
- Do NOT repeat the question
- Output ONLY the answer, nothing else
""".strip()


USER_TEMPLATE = """\
Question: {query}

Research gathered:
{research}

Write the final answer to the question above.
""".strip()


class Generator:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.client = make_llm_client(config)

    def generate(self, query: str, memory: Memory) -> str:
        """Generate the final answer given the query and full memory."""
        research = memory.get_all_results()
        if not research:
            # Edge case: no research gathered — attempt zero-shot answer
            research = "No research was gathered. Answer based on general knowledge."

        user_prompt = USER_TEMPLATE.format(
            query=query,
            research=research,
        )
        answer = self.client.generate(SYSTEM_PROMPT, user_prompt)
        return answer.strip()
