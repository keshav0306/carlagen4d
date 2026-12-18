"""Single place the LLM backend is chosen. Every agent reaches it through
base_agent / base_qwen. See anthropic_agent.py for the
environment variables (Anthropic API, or an OpenAI-compatible endpoint for
open-weight models via ANTHROPIC_TRANSPORT=openai)."""
from anthropic_agent import BaseAgent  # noqa: F401


def backend_name():
    return "anthropic"
