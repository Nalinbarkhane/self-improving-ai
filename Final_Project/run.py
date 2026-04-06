import modal

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.12")
    .env({"PYTHONUNBUFFERED": "1"})
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install([
        "peft==0.18.1",
        "transformers==5.4.0",
        "trl==1.0.0",
        "datasets",
        "wandb",
        "accelerate",
    ])
    .add_local_dir(".", "/root")
)

app = modal.App("grpo-lora")

hf   = modal.Volume.from_name("hf",   version=2, create_if_missing=True)
runs = modal.Volume.from_name("runs", version=2, create_if_missing=True)

hf_secret = modal.Secret.from_name("huggingface-secret")


@app.function(
    image=image,
    gpu="L40S",
    volumes={
        "/root/.cache/huggingface": hf,
        "/runs": runs,
    },
    secrets=[hf_secret],
    timeout=86400,
)
def run(code_path: str):
    import subprocess
    subprocess.run(["python", code_path], check=True)


@app.local_entrypoint()
def main():
    run.remote("/root/eval_checkpoints.py")
