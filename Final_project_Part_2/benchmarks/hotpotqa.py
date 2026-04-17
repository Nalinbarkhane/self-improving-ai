"""
HotpotQA benchmark — multi-hop QA requiring reasoning over multiple Wikipedia passages.
Paper: Yang et al. (2018) "HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering"
HF:   hotpotqa/hotpot_qa (config: fullwiki)
"""
from typing import List, Dict, Any, Optional
from .base import BaseBenchmark


class HotpotQABenchmark(BaseBenchmark):
    name = "hotpotqa"

    def load(self, split: str = "validation", max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        split_map = {"train": "train", "validation": "validation", "test": "test"}
        ds_split = split_map.get(split, "validation")

        for dataset_id, cfg in [
            ("hotpotqa/hotpot_qa", "fullwiki"),
            ("RUC-NLPIR/FlashRAG_datasets", "hotpotqa"),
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
            raise RuntimeError("Could not load HotpotQA from HuggingFace.")

        samples = []
        for row in ds:
            question = row.get("question") or row.get("input") or ""
            answer   = row.get("answer")   or row.get("answers") or ""
            if isinstance(answer, list):
                answers = [str(a) for a in answer]
            else:
                answers = [str(answer)]
            if question and answers and answers != [""]:
                samples.append({"question": question, "answers": answers})

        if max_samples:
            samples = samples[:max_samples]
        return samples
