"""
MuSiQue benchmark — multi-hop QA requiring 2-4 hops of reasoning.
Paper: Trivedi et al. (2022) "MuSiQue: Multihop Questions via Single-hop Question Composition"
HF:   dgslibisey/MuSiQue or rchanS/musique-full
"""
from typing import List, Dict, Any, Optional
from .base import BaseBenchmark


class MuSiQueBenchmark(BaseBenchmark):
    name = "musique"

    def load(self, split: str = "validation", max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        split_map = {"train": "train", "validation": "validation", "test": "test"}
        ds_split = split_map.get(split, "validation")

        for dataset_id, cfg in [
            ("dgslibisey/MuSiQue", None),
            ("rchanS/musique-full", None),
            ("RUC-NLPIR/FlashRAG_datasets", "musique"),
        ]:
            try:
                if cfg:
                    ds = load_dataset(dataset_id, cfg, split=ds_split, trust_remote_code=False)
                else:
                    ds = load_dataset(dataset_id, split=ds_split, trust_remote_code=False)
                break
            except Exception:
                continue
        else:
            raise RuntimeError("Could not load MuSiQue from HuggingFace.")

        samples = []
        for row in ds:
            question = row.get("question") or row.get("input") or ""
            answer   = row.get("answer")   or row.get("answers") or ""
            if isinstance(answer, list):
                answers = [str(a) for a in answer]
            else:
                answers = [str(answer)]
            # MuSiQue has "answerable" flag — only include answerable questions
            if row.get("answerable", True) and question and answers != [""]:
                samples.append({"question": question, "answers": answers})

        if max_samples:
            samples = samples[:max_samples]
        return samples
