"""
Reward functions for Flow-GRPO training.

For search benchmarks: binary exact match (0 or 1)
For WebShop:          continuous attribute-match score (0 to 1)
"""
import re
import string
from typing import List
from collections import Counter


def normalize_answer(s: str) -> str:
    """Standard QA normalization: lower, remove articles/punctuation/extra spaces."""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    def white_space_fix(text):
        return " ".join(text.split())
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def exact_match(prediction: str, ground_truth: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens  = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)
    common   = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall    = num_same / len(truth_tokens)
    return 2 * precision * recall / (precision + recall)


def search_reward(prediction: str, ground_truths: List[str]) -> float:
    """
    Reward for search-intensive benchmarks (Bamboogle, 2Wiki, HotpotQA, MuSiQue).

    Returns:
        1.0 if exact match with any ground truth
        0.5 if F1 >= 0.5 with any ground truth
        0.0 otherwise
    """
    if not ground_truths:
        return 0.0
    # Exact match with any ground truth
    for gt in ground_truths:
        if exact_match(prediction, gt) == 1.0:
            return 1.0
    # Partial credit via F1
    best_f1 = max(f1_score(prediction, gt) for gt in ground_truths)
    if best_f1 >= 0.5:
        return 0.5
    return 0.0


def webshop_reward(env_reward: float) -> float:
    """
    Reward from the WebShop environment (already 0-1).
    We use it directly as the trajectory reward for Flow-GRPO.
    """
    return float(env_reward)


def gaia_reward(prediction: str, ground_truth: str) -> float:
    """
    GAIA uses exact match (normalized).
    """
    return exact_match(prediction, ground_truth)
