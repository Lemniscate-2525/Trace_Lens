"""TraceLens modular OpenTelemetry GenAI instrumentation adapters (Phase 3)."""

from instrumentation.anthropic_adapter import (
    AnthropicAdapter,
    enable_anthropic_auto_instrumentation,
)
from instrumentation.config import InstrumentationConfig
from instrumentation.context import user_context
from instrumentation.google_genai_adapter import (
    GoogleGenAIAdapter,
    enable_google_genai_auto_instrumentation,
)
from instrumentation.langchain_adapter import (
    TraceLensLangChainCallback,
    enable_langchain_auto_instrumentation,
)
from instrumentation.llamaindex_adapter import (
    TraceLensLlamaIndexHandler,
    enable_llamaindex_auto_instrumentation,
)
from instrumentation.openai_adapter import OpenAIAdapter, enable_openai_auto_instrumentation
from instrumentation.provider import TraceLensTelemetry
from instrumentation.vllm_adapter import VLLMAdapter

__all__ = [
    "AnthropicAdapter",
    "GoogleGenAIAdapter",
    "InstrumentationConfig",
    "OpenAIAdapter",
    "TraceLensLangChainCallback",
    "TraceLensLlamaIndexHandler",
    "TraceLensTelemetry",
    "VLLMAdapter",
    "enable_anthropic_auto_instrumentation",
    "enable_google_genai_auto_instrumentation",
    "enable_langchain_auto_instrumentation",
    "enable_llamaindex_auto_instrumentation",
    "enable_openai_auto_instrumentation",
    "user_context",
]
