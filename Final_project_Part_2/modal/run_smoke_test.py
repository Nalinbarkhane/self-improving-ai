"""
Modal launcher for the Flow-GRPO smoke test.
Should complete in < 10 minutes on L40S.

Usage:
  modal run modal/run_smoke_test.py
"""
import modal
import sys
import os

train_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.12")
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install([
        "peft==0.18.1",
        "transformers==5.4.0",
        "trl==1.0.0",
        "datasets",
        "accelerate",
        "wikipedia",
        "ddgs",
        "tqdm",
        "numpy",
        "requests",
        "hf_transfer",
        "huggingface-hub",
        "pyyaml",
    ])
    .add_local_dir(".", "/root/agentflow_project")
)

app = modal.App("agentflow-smoke-test")

hf_cache  = modal.Volume.from_name("hf-cache-v2",   create_if_missing=True)
runs      = modal.Volume.from_name("agentflow-runs", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")


@app.function(
    image=train_image,
    gpu="L40S",           # cheapest GPU — 0.8B fits easily, ~$2.46/hr
    timeout=600,          # 10-minute hard cap per professor's guidelines
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/runs": runs,
    },
    secrets=[hf_secret],
)
def smoke_test():
    import sys
    sys.path.insert(0, "/root/agentflow_project")
    from train.smoke_test import run_smoke_test
    run_smoke_test(dry_run=False)
    runs.commit()


@app.local_entrypoint()
def main():
    print("Launching smoke test on L40S (10 min cap)...")
    smoke_test.remote()
    print("Smoke test complete!")
