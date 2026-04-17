"""
Base class and shared utilities for all AgentFlow benchmarks.
"""
import re
import string
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from collections import Counter


# ---------------------------------------------------------------------------
# String normalization & metrics (standard QA evaluation)
# ---------------------------------------------------------------------------

def normalize_answer(s: str) -> str:
    """Lower text, remove articles, punctuation, and extra whitespace."""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def white_space_fix(text):
        return " ".join(text.split())

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction: str, ground_truth: str) -> float:
    """Token-level F1 score (standard for QA)."""
    pred_tokens  = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)
    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall    = num_same / len(truth_tokens)
    return 2 * precision * recall / (precision + recall)


def best_exact_match(prediction: str, ground_truths: List[str]) -> float:
    """Return 1.0 if prediction matches any ground truth."""
    return max(exact_match_score(prediction, gt) for gt in ground_truths)


def best_f1(prediction: str, ground_truths: List[str]) -> float:
    """Return the best F1 over all ground truths."""
    return max(f1_score(prediction, gt) for gt in ground_truths)


# ---------------------------------------------------------------------------
# Base benchmark class
# ---------------------------------------------------------------------------

class BaseBenchmark(ABC):
    name: str = "base"

    @abstractmethod
    def load(self, split: str = "validation", max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Load the benchmark dataset.
        Returns a list of dicts with at least:
          - "question": str
          - "answers": List[str]  (acceptable ground-truth answers)
        """
        ...

    def evaluate(self, agent, split: str = "validation", max_samples: Optional[int] = None,
                 verbose: bool = False) -> Dict[str, float]:
        """
        Run the agent on this benchmark and return metrics.

        Args:
            agent:       An AgentFlow instance (or any callable(query) -> str)
            split:       Dataset split to use
            max_samples: Cap on number of examples
            verbose:     Print per-example predictions

        Returns:
            dict with "exact_match" and "f1" keys
        """
        from tqdm import tqdm
        samples = self.load(split=split, max_samples=max_samples)
        em_scores, f1_scores = [], []

        for i, sample in enumerate(tqdm(samples, desc=f"[{self.name}]")):
            question = sample["question"]
            answers  = sample["answers"]

            # Agent may be an AgentFlow instance or a plain function
            if hasattr(agent, "run"):
                prediction = agent.run(question)
            else:
                prediction = agent(question)

            em = best_exact_match(prediction, answers)
            f1 = best_f1(prediction, answers)
            em_scores.append(em)
            f1_scores.append(f1)

            if verbose:
                print(f"\n[{i+1}/{len(samples)}] Q: {question}")
                print(f"  Pred:  {prediction[:200]}")
                print(f"  Truth: {answers[0][:100]}")
                print(f"  EM={em:.0f}  F1={f1:.2f}")

        results = {
            "exact_match": sum(em_scores) / len(em_scores) * 100,
            "f1":          sum(f1_scores) / len(f1_scores) * 100,
            "n_samples":   len(samples),
        }
        print(f"\n[{self.name}] EM={results['exact_match']:.1f}%  F1={results['f1']:.1f}%  "
              f"(n={results['n_samples']})")
        return results
