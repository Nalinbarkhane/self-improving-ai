"""
GAIA benchmark — General AI Assistants benchmark requiring tool use and reasoning.
Paper: Mialon et al. (2023) "GAIA: a benchmark for General AI Assistants"
HF:   gaia-benchmark/GAIA (requires HF access approval)
"""
from typing import List, Dict, Any, Optional
from .base import BaseBenchmark


class GAIABenchmark(BaseBenchmark):
    name = "gaia"

    def __init__(self, level: int = 1):
        """
        Args:
            level: GAIA difficulty level (1=easy, 2=medium, 3=hard)
        """
        self.level = level

    def load(self, split: str = "validation", max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        try:
            ds = load_dataset(
                "gaia-benchmark/GAIA",
                "2023_all",
                split=split,
                trust_remote_code=True,
            )
        except Exception as e:
            raise RuntimeError(
                f"Could not load GAIA: {e}\n"
                "GAIA requires HuggingFace access approval. "
                "Request access at: https://huggingface.co/datasets/gaia-benchmark/GAIA"
            )

        samples = []
        for row in ds:
            # Filter by level if specified
            if self.level and row.get("Level") != self.level:
                continue
            question = row.get("Question") or row.get("question") or ""
            answer   = row.get("Final answer") or row.get("answer") or ""
            if isinstance(answer, list):
                answers = [str(a) for a in answer]
            else:
                answers = [str(answer)]
            if question:
                samples.append({
                    "question": question,
                    "answers":  answers,
                    "level":    row.get("Level", 1),
                })

        if max_samples:
            samples = samples[:max_samples]
        return samples
