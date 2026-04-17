"""
Bamboogle benchmark — 125 two-hop questions requiring Google searches.
Paper: Press et al. (2022) "Measuring and Narrowing the Compositionality Gap in Language Models"
HF: PeterBaiBai/Bamboogle or RUC-NLPIR/FlashRAG_datasets
"""
from typing import List, Dict, Any, Optional
from .base import BaseBenchmark


class BamboogleBenchmark(BaseBenchmark):
    name = "bamboogle"

    def load(self, split: str = "test", max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        # Try multiple dataset locations
        for dataset_id, cfg in [
            ("PeterBaiBai/Bamboogle", None),
            ("RUC-NLPIR/FlashRAG_datasets", "bamboogle"),
        ]:
            try:
                if cfg:
                    ds = load_dataset(dataset_id, cfg, split=split, trust_remote_code=False)
                else:
                    ds = load_dataset(dataset_id, split=split, trust_remote_code=False)
                break
            except Exception:
                continue
        else:
            raise RuntimeError("Could not load Bamboogle from HuggingFace. "
                               "Try: pip install datasets and check your internet connection.")

        samples = []
        for row in ds:
            question = row.get("question") or row.get("input") or ""
            answer   = row.get("golden_answers") or row.get("answer") or row.get("output") or ""
            if isinstance(answer, list):
                answers = [str(a) for a in answer]
            else:
                answers = [str(answer)]
            if question and answers and answers != [""]:
                samples.append({"question": question, "answers": answers})

        if max_samples:
            samples = samples[:max_samples]
        return samples
