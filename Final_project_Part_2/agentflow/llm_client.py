"""
Unified LLM client supporting:
  1. OpenAI-compatible API (vLLM / SGLang servers, or real OpenAI)
  2. Local HuggingFace transformers (for small models / testing)
"""
import re
import os
import time
from typing import Optional
from pathlib import Path

# Load .env if present
_env_path = Path(__file__).parent.parent / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

from .config import ModelConfig


# ---------------------------------------------------------------------------
# OpenAI-compatible client (vLLM / SGLang)
# ---------------------------------------------------------------------------

class OpenAICompatibleClient:
    """Calls any OpenAI-compatible chat completion endpoint."""

    def __init__(self, config: ModelConfig):
        portkey_key = os.getenv("PORTKEY_API_KEY", "")
        virtual_key = os.getenv("PORTKEY_VIRTUAL_KEY", "deepinfra")
        if portkey_key:
            from portkey_ai import Portkey
            self.client = Portkey(api_key=portkey_key, virtual_key=virtual_key)
        else:
            from openai import OpenAI
            api_key = config.api_key or os.getenv("INFERENCE_API_KEY", os.getenv("OPENAI_API_KEY", "EMPTY"))
            self.client = OpenAI(api_key=api_key, base_url=config.api_base)
        self.config = config

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ]
        max_retries = 5
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model_name,
                    messages=messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    top_p=self.config.top_p,
                )
                break
            except Exception as e:
                err = str(e)
                if attempt < max_retries - 1 and ("500" in err or "429" in err or "busy" in err.lower() or "inference error" in err.lower()):
                    wait = 10 * (attempt + 1)
                    print(f"  [retry {attempt+1}/{max_retries}] DeepInfra error, waiting {wait}s... ({err[:80]})")
                    time.sleep(wait)
                else:
                    raise
        msg = response.choices[0].message
        text = msg.content or ""
        # Strip <think>...</think> blocks first
        text = _strip_thinking(text)
        # DeepInfra: non-thinking Qwen3.5 models put output in reasoning_content
        # Only fall back if content is truly empty after stripping think tokens
        if not text.strip():
            reasoning = getattr(msg, "reasoning_content", "") or ""
            # reasoning_content for thinking models = internal monologue (don't use)
            # reasoning_content for non-thinking models = the actual answer (use it)
            # Heuristic: if it's short and doesn't contain "Thinking Process", use it
            if reasoning and "Thinking Process" not in reasoning and len(reasoning) < 2000:
                text = reasoning
        return text.strip()


# ---------------------------------------------------------------------------
# Local transformers client
# ---------------------------------------------------------------------------

class TransformersClient:
    """Runs inference locally using HuggingFace transformers."""

    def __init__(self, config: ModelConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        import torch
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ]
        # Apply chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                do_sample=self.config.temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        result = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        if self.config.thinking_mode:
            result = _strip_thinking(result)
        return result.strip()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_llm_client(config: ModelConfig):
    """Return the appropriate LLM client for the given config."""
    if config.backend == "transformers":
        return TransformersClient(config)
    else:
        return OpenAICompatibleClient(config)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks from Qwen3.5 thinking-mode output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
