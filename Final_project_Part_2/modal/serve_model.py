"""
Modal: Serve a model with vLLM (OpenAI-compatible API).

Usage:
  modal run modal/serve_model.py --model_name "Qwen/Qwen2.5-7B-Instruct"
  modal run modal/serve_model.py --model_name "Qwen/Qwen3.5-9B"
  modal run modal/serve_model.py --model_name "Qwen/Qwen3.5-27B" --gpu A100-80GB

The server exposes an OpenAI-compatible endpoint at the Modal web URL.
Point your AgentFlow config at that URL.
"""
import modal
import subprocess
import sys
import os

# ---------------------------------------------------------------------------
# Modal image — vLLM with CUDA
# ---------------------------------------------------------------------------

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.12")
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install([
        "vllm>=0.8.0",
        "hf_transfer",
        "huggingface-hub",
        "transformers>=4.44.0",
        "accelerate",
    ])
)

app = modal.App("agentflow-serve")

hf_cache = modal.Volume.from_name("hf-cache-v2", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")


# ---------------------------------------------------------------------------
# GPU requirements per model size
# ---------------------------------------------------------------------------

GPU_MAP = {
    "0.8B": "L40S",
    "2B":   "L40S",
    "4B":   "L40S",
    "7B":   "A100",
    "9B":   "A100",
    "27B":  "A100-80GB",
}


def get_gpu_for_model(model_name: str) -> str:
    for size, gpu in GPU_MAP.items():
        if size in model_name:
            return gpu
    return "A100"


@app.function(
    image=vllm_image,
    gpu="A100",
    timeout=3600 * 4,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[hf_secret],
    # Expose the vLLM server as a web endpoint
    allow_concurrent_inputs=100,
)
@modal.web_server(port=8000)
def serve_vllm(model_name: str = "Qwen/Qwen2.5-7B-Instruct"):
    """Launch vLLM server for the specified model."""
    extra_args = []
    # Enable thinking mode parsing for Qwen3.5 larger models
    if "Qwen3.5" in model_name and any(s in model_name for s in ["4B","9B","27B"]):
        extra_args += ["--reasoning-parser", "qwen3"]

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model",      model_name,
        "--port",       "8000",
        "--host",       "0.0.0.0",
        "--dtype",      "bfloat16",
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.90",
        "--enforce-eager",
    ] + extra_args

    print(f"Launching vLLM: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


@app.local_entrypoint()
def main(model_name: str = "Qwen/Qwen2.5-7B-Instruct"):
    print(f"Serving model: {model_name}")
    print("Once running, the URL will appear in Modal dashboard.")
    print("Set api_base to: <modal_url>/v1")
