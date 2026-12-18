"""
Drop-in replacement for the original OpenAI/Qwen BaseAgent.

The background designer agent (designer_qwen) was
written against the OpenAI *Responses API*:
  * tools are flat dicts: {"type":"function","name":...,"description":...,"parameters":...}
  * pipeline() returns an object exposing `.output`, a list of items where a
    message item has `.type=="message"` and `.content=[block(type="output_text",
    text=...)]`.

This shim reuses the shared BaseAgent (llm_backend) but adapts the tool schema and the returned response object so the
Qwen agents keep working unchanged.
"""
from typing import Any, List, Optional

from llm_backend import BaseAgent as _LLMBase


class _OutBlock:
    def __init__(self, text: str):
        self.type = "output_text"
        self.text = text


class _OutMessage:
    def __init__(self, text: str):
        self.type = "message"
        self.content = [_OutBlock(text)]


class _ResponsesShim:
    """Mimics the OpenAI Responses API response object the Qwen agents read."""
    def __init__(self, text: str, model: str):
        self.output = [_OutMessage(text)]
        self.output_text = text
        self.model = model
        self.stop_reason = "end_turn"


class BaseAgent(_LLMBase):
    def __init__(self, name: str, instructions: Optional[str] = None,
                 model: str = "qwen3", reasoning: Optional[Any] = None,
                 max_iterations: int = 1000, **kwargs):
        super().__init__(name=name, instructions=instructions, model=model,
                         max_iterations=max_iterations, **kwargs)
        self.reasoning = reasoning

    def _to_openai_tools(self):
        """Accept anthropic-style, flat Responses-style, or chat-completions
        tool dicts and normalize to chat/completions format."""
        if not self.tools:
            return None
        out = []
        for t in self.tools:
            if "function" in t and isinstance(t["function"], dict):
                out.append(t)  # already chat/completions shape
                continue
            params = t.get("parameters") or t.get("input_schema") or {
                "type": "object", "properties": {}}
            out.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", "") or "",
                    "parameters": params,
                },
            })
        return out

    def pipeline(self, prompt: str):
        resp = super().pipeline(prompt)
        if resp is None:
            return None
        text = "".join(
            getattr(b, "text", "") for b in resp.content
            if getattr(b, "type", None) == "text"
        )
        return _ResponsesShim(text, self.model)
