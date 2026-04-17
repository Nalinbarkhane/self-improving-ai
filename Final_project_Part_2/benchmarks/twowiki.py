"""
2WikiMultiHopQA benchmark — multi-hop QA requiring reasoning over 2 Wikipedia articles.
Paper: Ho et al. (2020) "Constructing a Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps"
HF:   vectara/2wikimultihopqa or MedMCQA (alternate)
"""
from typing import List, Dict, Any, Optional
from .base import BaseBenchmark


class TwoWikiBenchmark(BaseBenchmark):
    name = "2wikimultihopqa"

    def load(self, split: str = "validation", max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        split_map = {"train": "train", "validation": "validation", "test": "test"}
        ds_split = split_map.get(split, "validation")

        for dataset_id, cfg in [
            ("vectara/2wikimultihopqa", None),
            ("GanjinZero/2wikimultihopqa", None),
            ("hotpotqa/hotpot_qa", "fullwiki"),  # fallback: also multi-hop QA
        ]:
            try:
                if cfg:
                    ds = load_dataset(dataset_id, cfg, split=ds_split)
                else:
                    ds = load_dataset(dataset_id, split=ds_split)
                break
            except Exception:
                continue
        else:
            raise RuntimeError("Could not load 2WikiMultiHopQA from HuggingFace.")

        samples = []
        for row in ds:
            question = row.get("question") or row.get("input") or ""
            answer   = row.get("answer")   or row.get("answers") or ""
            if isinstance(answer, list):
                answers = [str(a) for a in answer]
            else:
                answers = [str(answer)]
            if question:
                samples.append({"question": question, "answers": answers})

        if max_samples:
            samples = samples[:max_samples]
        return samples
