"""
Configuration dataclasses for AgentFlow.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    """Configuration for the LLM backend."""
    # Model identifier (HuggingFace model ID or server model name)
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    # Backend: "openai_api" (for vLLM/SGLang servers) or "transformers" (local)
    backend: str = "openai_api"
    # OpenAI-compatible API base URL (for vLLM/SGLang)
    api_base: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    # Generation parameters
    temperature: float = 0.7
    max_tokens: int = 512
    top_p: float = 0.95
    # Whether model uses thinking mode (Qwen3.5 larger models)
    thinking_mode: bool = False


@dataclass
class AgentConfig:
    """Configuration for the AgentFlow agent."""
    max_turns: int = 7
    # Tools available to the agent
    tools: List[str] = field(default_factory=lambda: [
        "wikipedia_search", "google_search", "python_coder"
    ])
    # WebShop-specific tools (replaces above when running WebShop)
    webshop_tools: List[str] = field(default_factory=lambda: [
        "webshop_search", "webshop_click", "webshop_buy"
    ])
    # Verifier threshold: STOP if confidence >= this
    stop_threshold: float = 0.8
    # Whether to use WebShop mode
    webshop_mode: bool = False


# Predefined model configs for convenience
QWEN_25_7B = ModelConfig(model_name="Qwen/Qwen2.5-7B-Instruct", thinking_mode=False)
QWEN_35_08B = ModelConfig(model_name="Qwen/Qwen3.5-0.8B", thinking_mode=False)
QWEN_35_2B  = ModelConfig(model_name="Qwen/Qwen3.5-2B",  thinking_mode=False)
QWEN_35_4B  = ModelConfig(model_name="Qwen/Qwen3.5-4B",  thinking_mode=True, max_tokens=4000)
QWEN_35_9B  = ModelConfig(model_name="Qwen/Qwen3.5-9B",  thinking_mode=True, max_tokens=4000)
QWEN_35_27B = ModelConfig(model_name="Qwen/Qwen3.5-27B", thinking_mode=True, max_tokens=4000)

ALL_QWEN35_MODELS = [
    QWEN_35_08B, QWEN_35_2B, QWEN_35_4B, QWEN_35_9B, QWEN_35_27B
]
