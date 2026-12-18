"""
LLM backend for all CARLAGen4D agents: the Anthropic Messages API, with an optional
OpenAI-compatible chat/completions transport for open-weight models.

The agent harness (constructor signature, `build_tools_from_functions`, tool loop,
`_early_stop_code` hook, Anthropic-shaped `_Response`/`_Block` objects) is shared by
every agent subclass (`layout_agent`, `designer_qwen`, `scene_traj_agent`, ...).

Environment
-----------
  ANTHROPIC_API_KEY                          API key for the Messages API
  ANTHROPIC_MODEL                            model id (default claude-sonnet-5)
  ANTHROPIC_MAX_TOKENS                       max output tokens per call
  ANTHROPIC_THINKING                         extended-thinking budget (off by default)
  ANTHROPIC_EFFORT                           output_config.effort low|medium|high|xhigh|max
  ANTHROPIC_PROMPT_CACHE                     prompt caching on/off (default on)
  LLM_TEMPERATURE                            sampling temperature
  LLM_TRACE_PATH                             JSONL usage/provenance log
  ANTHROPIC_TRANSPORT=openai                 use an OpenAI-compatible endpoint instead:
    OPENAI_COMPAT_BASE, OPENAI_API_KEY       its base URL (.../v1) and key
"""
from __future__ import annotations

import inspect
import json
import os
import pathlib
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

ANTHROPIC_BASE = os.environ.get("ANTHROPIC_BASE", "https://api.anthropic.com")
ANTHROPIC_ENDPOINT = ANTHROPIC_BASE.rstrip("/") + "/v1/messages"
ANTHROPIC_VERSION = os.environ.get("ANTHROPIC_VERSION", "2023-06-01")

DEFAULT_BETAS = [
    "interleaved-thinking-2025-05-14",
    "context-management-2025-06-27",
]

DEFAULT_MODEL = (os.environ.get("ANTHROPIC_MODEL")
                
                 or "claude-sonnet-5")
MAX_OUTPUT_TOKENS = int(os.environ.get("ANTHROPIC_MAX_TOKENS", "24000"))
# Consecutive output-cap truncations (no tool call, no text) tolerated before
# the run is failed rather than silently ended. See pipeline() below.
MAX_TRUNCATION_RETRIES = int(os.environ.get("ANTHROPIC_TRUNCATION_RETRIES", "3"))
TRACE_PATH = os.environ.get("LLM_TRACE_PATH", "").strip()
_TRACE_LOCK = threading.Lock()

# Model ids this backend will send as-is. The historical agents still pass
# legacy names ("qwen3", "claude-sonnet-4-5", "claude-opus-4.8") that the
# Messages API rejects, so anything unrecognised is remapped to the default.
# The remap is announced once — a typo'd
# model that quietly runs something else is a reproducibility hazard.
KNOWN_MODELS = {
    "claude-opus-5", "claude-sonnet-5", "claude-fable-5-1",
    "claude-haiku-4-5-20251001",
}
_WARNED_MODELS = set()


def _trace_record(record: Dict[str, Any]) -> None:
    """Append one JSONL provenance record. Never receives auth headers."""
    path = os.environ.get("LLM_TRACE_PATH", TRACE_PATH).strip()
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    line = json.dumps(record, ensure_ascii=True, default=str)
    with _TRACE_LOCK:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


_PROMPT_CACHE_DISABLED = False


def _prompt_cache_enabled() -> bool:
    """On unless ANTHROPIC_PROMPT_CACHE=0 or the endpoint rejected cache_control."""
    if _PROMPT_CACHE_DISABLED:
        return False
    return os.environ.get("ANTHROPIC_PROMPT_CACHE", "1").strip() not in ("0", "false", "no")


def _redact_images(obj):
    """Copy of a message list with base64 image data replaced by a size marker,
    so traces record that an image was sent without storing megabytes of PNG."""
    if isinstance(obj, list):
        return [_redact_images(x) for x in obj]
    if isinstance(obj, dict):
        if obj.get("type") == "image" and isinstance(obj.get("source"), dict) \
                and obj["source"].get("type") == "base64":
            src = dict(obj["source"])
            src["data"] = f"<{len(src.get('data') or '')} base64 chars omitted from trace>"
            return {**obj, "source": src}
        return {k: _redact_images(v) for k, v in obj.items()}
    return obj


def _resolve_model(passed: Optional[str]) -> str:
    env = os.environ.get("ANTHROPIC_MODEL")
    if env:
        return env
    if passed and passed in KNOWN_MODELS:
        return passed
    if passed and passed not in _WARNED_MODELS:
        _WARNED_MODELS.add(passed)
        print(f"[anthropic_agent] model {passed!r} is not a Messages API id; "
              f"using {DEFAULT_MODEL!r}. Set ANTHROPIC_MODEL to override.")
    return DEFAULT_MODEL


# ── credentials: environment variables only ──────────────────────────────────
def resolve_token() -> str:
    if os.environ.get("ANTHROPIC_TRANSPORT", "").strip().lower() == "openai":
        return os.environ.get("OPENAI_API_KEY", "").strip()
    return os.environ.get("ANTHROPIC_API_KEY", "").strip()


# ── Response shim objects  ────────────────────
class _Block:
    def __init__(self, type: str, text: Optional[str] = None, name: Optional[str] = None,
                 input: Optional[dict] = None, id: Optional[str] = None):
        self.type = type
        self.text = text
        self.name = name
        self.input = input
        self.id = id


class _Response:
    def __init__(self, content: List[_Block], model: str, stop_reason: str):
        self.content = content
        self.model = model
        self.stop_reason = stop_reason


class BaseAgent:
    def __init__(self, name: str, instructions: Optional[str] = None,
                 model: str = DEFAULT_MODEL, thinking_budget: Optional[int] = None,
                 max_iterations: int = 30, max_iter: Optional[int] = None, **kwargs):
        self.name = name
        self.instructions = instructions
        self.model = _resolve_model(model)
        self.thinking_budget = thinking_budget
        mi = max_iter if max_iter is not None else max_iterations
        self.max_iterations = mi
        self.max_iter = mi
        self.tools: List[Dict] = []
        self.token = resolve_token()

    # ── Tool schema — already Anthropic-native, so this is the storage form ──
    def build_tools_from_functions(self, functions):
        """Anthropic tool definitions from Python methods.

        Types come from annotations (including string annotations written under
        ``from __future__ import annotations``); each parameter's description is
        parsed from the numpy-style ``Parameters`` section of the docstring, so the
        model sees what every argument means instead of a bare ``string``.
        """
        import re as _re
        type_map = {"int": "integer", "float": "number", "bool": "boolean",
                    "dict": "object", "list": "array", "str": "string"}

        def json_type(ann):
            if ann is inspect.Parameter.empty:
                return "string"
            name = ann if isinstance(ann, str) else getattr(ann, "__name__", str(ann))
            base = _re.split(r"[\[|, ]", str(name).replace("typing.", "").replace("Optional[", ""))[0]
            base = {"Dict": "dict", "List": "list", "Any": "str"}.get(base, base)
            return type_map.get(base, "string")

        tools = []
        for fn in functions:
            sig = inspect.signature(fn)
            doc = inspect.getdoc(fn) or ""
            param_docs, summary = {}, doc
            m = _re.search(r"\n\s*Parameters\s*\n\s*-+\s*\n(.*?)(?:\n\s*\n\s*\w[\w ]*\n\s*-+|\Z)",
                           doc, _re.S)
            if m:
                summary = doc[:m.start()].strip()
                cur = None
                for line in m.group(1).splitlines():
                    hit = _re.match(r"\s*(\w+)\s*:\s*(.*)", line)
                    if hit and hit.group(1) in sig.parameters:
                        cur = hit.group(1)
                        param_docs[cur] = hit.group(2).strip()
                    elif cur and line.strip():
                        param_docs[cur] += " " + line.strip()
            properties, required = {}, []
            for pname, param in sig.parameters.items():
                if pname == "self":
                    continue
                prop = {"type": json_type(param.annotation)}
                if param_docs.get(pname):
                    prop["description"] = param_docs[pname]
                properties[pname] = prop
                if param.default is inspect.Parameter.empty:
                    required.append(pname)
            tools.append({
                "name": fn.__name__,
                "description": summary or fn.__doc__ or "",
                "input_schema": {"type": "object", "properties": properties,
                                 "required": required},
            })
        return tools

    def _to_anthropic_tools(self) -> Optional[List[Dict]]:
        """Normalize the three historical tool dialects to Anthropic shape.

        Accepts Anthropic (`input_schema`), flat Responses-style (`parameters`),
        and chat/completions (`{"function": {...}}`) entries.
        """
        if not self.tools:
            return None
        out = []
        for t in self.tools:
            if "function" in t and isinstance(t["function"], dict):
                fn = t["function"]
                out.append({"name": fn.get("name"),
                            "description": fn.get("description", "") or "",
                            "input_schema": fn.get("parameters")
                            or {"type": "object", "properties": {}}})
                continue
            schema = (t.get("input_schema") or t.get("parameters")
                      or {"type": "object", "properties": {}})
            out.append({"name": t.get("name"),
                        "description": t.get("description", "") or "",
                        "input_schema": schema})
        return [t for t in out if t.get("name")]

    # ── HTTP call with retries (streaming) ──────────────────────────────────
    # ── Optional OpenAI chat/completions transport (ANTHROPIC_TRANSPORT=openai) ──
    # For OpenAI-compatible servers whose Anthropic adapter buffers the whole reply (e.g. some
    # academic serving gateways send no bytes until generation ends and drop long requests, so long calls
    # return empty). The agent keeps its history in Anthropic blocks; this translates each call to
    # chat/completions with real token streaming and returns the SAME normalized dict as _post.
    # Off unless the env var is set, so the default Anthropic path is unchanged.
    @staticmethod
    def _oa_image(b: Dict) -> Optional[Dict]:
        src = b.get("source") or {}
        if src.get("type") == "base64":
            return {"type": "image_url", "image_url": {
                "url": "data:%s;base64,%s" % (src.get("media_type", "image/png"), src.get("data", ""))}}
        if src.get("type") == "url":
            return {"type": "image_url", "image_url": {"url": src.get("url")}}
        return None

    @staticmethod
    def _drop_img(b):
        note = {"type": "text", "text": "[image omitted: this model cannot read images]"}
        if not isinstance(b, dict):
            return b
        if b.get("type") == "image":
            return note
        if b.get("type") == "tool_result" and isinstance(b.get("content"), list):
            return {**b, "content": [note if (isinstance(x, dict) and x.get("type") == "image") else x
                                     for x in b["content"]]}
        return b

    def _to_openai_messages(self, system_text: Optional[str], msgs: List[Dict]) -> List[Dict]:
        # OPENAI_DROP_IMAGES=1: for text-only models (the server rejects any image part), replace each
        # image with a short text note. The agent then works without visual feedback -- state it.
        drop = os.environ.get("OPENAI_DROP_IMAGES", "").strip() in ("1", "true", "yes")
        if drop:
            msgs = [{**m, "content": ([self._drop_img(b) for b in m["content"]]
                                      if isinstance(m.get("content"), list) else m.get("content"))}
                    for m in msgs]
        out: List[Dict] = []
        if system_text:
            out.append({"role": "system", "content": system_text})
        for m in msgs:
            role, content = m.get("role"), m.get("content")
            if isinstance(content, str):
                out.append({"role": role, "content": content})
                continue
            if role == "assistant":
                text, calls = [], []
                for b in content or []:
                    if b.get("type") == "text" and b.get("text"):
                        text.append(b["text"])
                    elif b.get("type") == "tool_use":
                        calls.append({"id": b.get("id"), "type": "function", "function": {
                            "name": b.get("name"), "arguments": json.dumps(b.get("input") or {})}})
                msg = {"role": "assistant", "content": "\n".join(text)}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
                continue
            # user turn: tool results first (they must follow the assistant tool_calls), then
            # any text/images, including images a tool returned (tool messages are text-only)
            parts: List[Dict] = []
            tool_imgs: List[Dict] = []
            for b in content or []:
                t = b.get("type")
                if t == "tool_result":
                    c = b.get("content")
                    if isinstance(c, list):
                        txt = "\n".join(x.get("text", "") for x in c if x.get("type") == "text")
                        imgs = [self._oa_image(x) for x in c if x.get("type") == "image"]
                        imgs = [i for i in imgs if i]
                        if imgs:
                            txt = (txt + "\n" if txt else "") + "[%d image(s) attached in the next message]" % len(imgs)
                            tool_imgs.extend(imgs)
                    else:
                        txt = "" if c is None else str(c)
                    out.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": txt or "(empty)"})
                elif t == "text":
                    parts.append({"type": "text", "text": b.get("text", "")})
                elif t == "image":
                    i = self._oa_image(b)
                    if i:
                        parts.append(i)
            if tool_imgs:
                parts = [{"type": "text", "text": "Image(s) returned by the tool call(s) above:"}] + tool_imgs + parts
            if parts:
                out.append({"role": "user", "content": parts})
        return out

    def _post_openai(self, system_text: Optional[str], msgs: List[Dict]) -> Dict:
        base = os.environ.get("OPENAI_COMPAT_BASE", ANTHROPIC_BASE.rstrip("/").rsplit("/anthropic", 1)[0] + "/v1")
        endpoint = base.rstrip("/") + "/chat/completions"
        body: Dict[str, Any] = {"model": self.model, "messages": self._to_openai_messages(system_text, msgs),
                                "max_tokens": MAX_OUTPUT_TOKENS, "stream": True,
                                "stream_options": {"include_usage": True}}
        temperature = os.environ.get("LLM_TEMPERATURE")
        if temperature is not None:
            body["temperature"] = float(temperature)
        tools = self._to_anthropic_tools()
        if tools:
            body["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}}}} for t in tools]
        payload = json.dumps(body).encode()
        headers = {"Content-Type": "application/json", "Authorization": "Bearer %s" % self.token}
        read_timeout = float(os.environ.get("ANTHROPIC_READ_TIMEOUT", "300"))
        n_retry = int(os.environ.get("ANTHROPIC_RETRIES", "6"))
        stop_map = {"length": "max_tokens", "tool_calls": "tool_use", "stop": "end_turn"}
        last_err = None
        for attempt in range(n_retry):
            try:
                req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
                content, reasoning_chars = "", 0
                acc: Dict[int, Dict] = {}
                usage_raw: Dict[str, Any] = {}
                finish = None
                response_model = self.model
                started = time.monotonic()
                with urllib.request.urlopen(req, timeout=read_timeout) as resp:
                    for raw in resp:
                        line = raw.decode(errors="ignore").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if obj.get("error"):
                            raise RuntimeError("stream error: %s" % json.dumps(obj["error"])[:300])
                        response_model = obj.get("model") or response_model
                        if obj.get("usage"):
                            usage_raw = obj["usage"]
                        for ch in obj.get("choices") or []:
                            d = ch.get("delta") or {}
                            if d.get("content"):
                                content += d["content"]
                            r = d.get("reasoning") or d.get("reasoning_content")
                            if r:
                                reasoning_chars += len(r)
                            for tc in d.get("tool_calls") or []:
                                e = acc.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                                if tc.get("id"):
                                    e["id"] = tc["id"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    e["name"] += fn["name"]
                                if fn.get("arguments"):
                                    e["arguments"] += fn["arguments"]
                            if ch.get("finish_reason"):
                                finish = ch["finish_reason"]
                if finish is None:
                    # stream closed without a finish_reason: the server or a proxy cut it -> retry,
                    # never treat a silently truncated reply as the model ending its turn
                    raise ConnectionError("stream ended without finish_reason after %.0f s"
                                          % (time.monotonic() - started))
                tool_calls = [{"id": e["id"] or "call_%d" % i, "name": e["name"], "arguments": e["arguments"] or "{}"}
                              for i, e in sorted(acc.items()) if e["name"]]
                details = usage_raw.get("prompt_tokens_details") or {}
                usage = {"input_tokens": usage_raw.get("prompt_tokens", 0),
                         "output_tokens": usage_raw.get("completion_tokens", 0),
                         "cache_read_input_tokens": (details or {}).get("cached_tokens") or 0,
                         "reasoning_chars": reasoning_chars}
                normalized = {"content": content, "tool_calls": tool_calls, "model": response_model,
                              "usage": usage, "stop_reason": stop_map.get(finish, finish)}
                _trace_record({
                    "timestamp": datetime.now(timezone.utc).isoformat(), "agent": self.name,
                    "backend": "openai-compat", "endpoint": endpoint,
                    "model_requested": self.model, "model_returned": response_model,
                    "temperature": body.get("temperature"),
                    "duration_seconds": round(time.monotonic() - started, 6),
                    "system": system_text, "messages": _redact_images(msgs),
                    "response": normalized, "usage": usage, "attempt": attempt + 1})
                return normalized
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="ignore")
                last_err = "HTTP %s: %s" % (e.code, detail[:500])
                if e.code in (408, 429, 500, 502, 503, 504, 529):
                    print("[%s] %s; retry %d/%d" % (self.name, last_err[:120], attempt + 1, n_retry))
                    time.sleep(min(15 * (attempt + 1), 120))
                    continue
                raise RuntimeError(last_err)
            except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as e:
                last_err = "%s: %s" % (type(e).__name__, e)
                print("[%s] transient network error (%s); retry %d/%d" % (self.name, last_err, attempt + 1, n_retry))
                time.sleep(min(15 * (attempt + 1), 120))
        raise RuntimeError("[%s] OpenAI-compat call failed: %s" % (self.name, last_err))

    def _post(self, system_text: Optional[str], msgs: List[Dict]) -> Dict:
        """Call /v1/messages with streaming; return a normalized dict:
        {"content": str, "tool_calls": [...], "model": str, "usage": {...}}.

        Tool arguments arrive as
        `input_json_delta` fragments that must be concatenated before parsing.
        """
        if os.environ.get("ANTHROPIC_TRANSPORT", "").strip().lower() == "openai":
            return self._post_openai(system_text, msgs)
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": msgs,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "stream": True,
        }
        system_blocks: List[Dict] = []
        if system_text:
            system_blocks.append({"type": "text", "text": system_text})
        if system_blocks:
            body["system"] = system_blocks

        # Prompt caching. Every call of an agent loop resends the whole prefix
        # (72% of all map-agent input tokens were a byte-identical resend). One
        # explicit breakpoint on the last system block caches tools + system —
        # the stable prefix — and top-level automatic caching moves a breakpoint
        # along the growing conversation. Reads bill at ~0.1x base input.
        if _prompt_cache_enabled():
            if system_blocks:
                system_blocks[-1] = {**system_blocks[-1],
                                     "cache_control": {"type": "ephemeral"}}
            body["cache_control"] = {"type": "ephemeral"}

        tools = self._to_anthropic_tools()
        if tools:
            body["tools"] = tools
        temperature = os.environ.get("LLM_TEMPERATURE")
        if temperature is not None:
            body["temperature"] = float(temperature)
        thinking = getattr(self, "thinking_budget_tokens", None) or os.environ.get("ANTHROPIC_THINKING")
        if thinking:
            body["thinking"] = {"type": "enabled", "budget_tokens": int(thinking)}
            body.pop("temperature", None)  # not combinable with thinking
        # Reasoning effort (low|medium|high|xhigh|max) for models that think adaptively by
        # default; unset = the API default (high). Opt-in: nothing changes unless it is set.
        effort = (getattr(self, "effort", None) or os.environ.get("ANTHROPIC_EFFORT", "")).strip()
        if effort:
            body["output_config"] = {"effort": effort}

        payload = json.dumps(body).encode()
        betas = [b.strip() for b in os.environ.get(
            "ANTHROPIC_BETA", ",".join(DEFAULT_BETAS)).split(",") if b.strip()]
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "anthropic-version": ANTHROPIC_VERSION,
            "anthropic-beta": ",".join(betas),
            "x-api-key": self.token,
        }

        last_err = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(ANTHROPIC_ENDPOINT, data=payload,
                                             headers=headers, method="POST")
                content = ""
                blocks: Dict[int, Dict] = {}
                usage: Dict[str, Any] = {}
                stop_reason = None
                response_model = self.model
                started = time.monotonic()
                with urllib.request.urlopen(req, timeout=float(os.environ.get("ANTHROPIC_READ_TIMEOUT", "300"))) as resp:
                    for raw in resp:
                        line = raw.decode(errors="ignore").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if not data or data == "[DONE]":
                            continue
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        etype = obj.get("type")
                        if etype == "message_start":
                            msg = obj.get("message", {}) or {}
                            response_model = msg.get("model") or response_model
                            if msg.get("usage"):
                                usage.update(msg["usage"])
                        elif etype == "content_block_start":
                            cb = obj.get("content_block", {}) or {}
                            if cb.get("type") == "tool_use":
                                blocks[obj.get("index", 0)] = {
                                    "id": cb.get("id"), "name": cb.get("name"),
                                    "arguments": ""}
                        elif etype == "content_block_delta":
                            d = obj.get("delta", {}) or {}
                            if d.get("type") == "text_delta":
                                content += d.get("text", "")
                            elif d.get("type") == "input_json_delta":
                                e = blocks.get(obj.get("index", 0))
                                if e is not None:
                                    e["arguments"] += d.get("partial_json", "")
                        elif etype == "message_delta":
                            stop_reason = (obj.get("delta", {}) or {}).get(
                                "stop_reason", stop_reason)
                            if obj.get("usage"):
                                usage.update(obj["usage"])
                        elif etype == "error":
                            raise RuntimeError(
                                f"stream error: {json.dumps(obj.get('error'))[:300]}")

                tool_calls = []
                for idx in sorted(blocks):
                    e = blocks[idx]
                    if not e["name"]:
                        continue
                    tool_calls.append({"id": e["id"] or f"call_{idx}",
                                       "name": e["name"],
                                       "arguments": e["arguments"] or "{}"})
                normalized = {"content": content, "tool_calls": tool_calls,
                              "model": response_model, "usage": usage,
                              "stop_reason": stop_reason}
                _trace_record({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "agent": self.name,
                    "backend": "anthropic",
                    "model_requested": self.model,
                    "model_returned": response_model,
                    "temperature": body.get("temperature"),
                    "duration_seconds": round(time.monotonic() - started, 6),
                    "system": system_blocks,
                    "messages": _redact_images(msgs),
                    "response": normalized,
                    "usage": usage,
                })
                return normalized
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="ignore")
                last_err = f"HTTP {e.code}: {detail[:500]}"
                if e.code == 400 and "cache_control" in detail and "cache_control" in body:
                    # an endpoint/proxy that rejects caching: disable it and resend
                    global _PROMPT_CACHE_DISABLED
                    _PROMPT_CACHE_DISABLED = True
                    print(f"[{self.name}] prompt caching rejected by the endpoint; "
                          f"continuing without it ({detail[:160]})")
                    body.pop("cache_control", None)
                    for blk in body.get("system") or []:
                        blk.pop("cache_control", None)
                    payload = json.dumps(body).encode()
                    continue
                if e.code in (429, 500, 502, 503, 529):
                    time.sleep(min(2 ** attempt, 30))
                    continue
                raise RuntimeError(last_err)
            except (urllib.error.URLError, TimeoutError, socket.timeout,
                    ConnectionError) as e:
                # socket.timeout is only an alias of TimeoutError from Python
                # 3.10; on the 3.7/3.8 CARLA envs a mid-stream read timeout
                # ("The read operation timed out") is a bare OSError subclass
                # and used to escape this retry loop, killing a whole run.
                last_err = f"{type(e).__name__}: {e}"
                print(f"[{self.name}] transient network error ({last_err}); "
                      f"retry {attempt + 1}/6")
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"[{self.name}] Anthropic call failed: {last_err}")

    @staticmethod
    def _tool_result_content(result: Any):
        """tool_result content for the Messages API.

        Text and image blocks pass through as blocks — the API accepts images
        inside tool_result — so an image-returning tool (critique_dsl_with_image)
        is actually seen by the model. Anything else is stringified.
        """
        if isinstance(result, list) and any(
                isinstance(b, dict) and b.get("type") == "image" for b in result):
            blocks = []
            for b in result:
                if isinstance(b, dict) and b.get("type") in ("text", "image"):
                    if b.get("type") == "text" and not (b.get("text") or "").strip():
                        continue
                    blocks.append(b)
            if blocks:
                return blocks
        return BaseAgent._tool_result_to_str(result)

    @staticmethod
    def _tool_result_to_str(result: Any) -> str:
        if isinstance(result, str):
            return result
        # image tools return a list of content blocks; degrade to text note
        if isinstance(result, list):
            parts = []
            for b in result:
                if isinstance(b, dict):
                    if b.get("type") == "text":
                        parts.append(b.get("text", ""))
                    elif b.get("type") in ("image", "image_url"):
                        parts.append("[image omitted in tool result]")
                    else:
                        parts.append(json.dumps(b)[:2000])
                else:
                    parts.append(str(b))
            return "\n".join(parts) if parts else "[empty tool result]"
        try:
            return json.dumps(result)
        except Exception:
            return str(result)

    # ── Main agent loop ─────────────────────────────────────────────────────
    def pipeline(self, prompt, continue_conversation: bool = False):
        """Agent tool loop; the
        history is kept natively in Anthropic blocks (no OpenAI round-trip).

        ``prompt`` is a string or a list of content blocks (text / image).

        ``continue_conversation=True`` appends ``prompt`` as the next user turn of
        this agent's previous conversation instead of starting a new one, so a
        refinement round keeps everything the agent already did: the API docs it
        read, the programs it ran, the errors it fixed. Without it every round
        re-read ~16k tokens of docs and rewrote the program from a prose critique
        alone.
        """
        content = ([{"type": "text", "text": prompt}] if isinstance(prompt, str)
                   else list(prompt))
        if continue_conversation and getattr(self, "_history", None):
            msgs: List[Dict] = self._history
            msgs.append({"role": "user", "content": content})
        else:
            msgs = [{"role": "user", "content": content}]
        self._history = msgs
        truncated = 0

        for _ in range(self.max_iter):
            # agents may shrink superseded history (old code, old reports) before each call
            compact = getattr(self, "compact_history", None)
            if callable(compact):
                compact(msgs)
            msg = self._post(self.instructions, msgs)
            tool_calls = msg.get("tool_calls") or []

            if not tool_calls:
                text = msg.get("content") or ""
                # A reply cut off by the output cap is NOT a finished turn.
                # Thinking models can spend the entire budget reasoning and
                # return no tool call and no text; treating that as end_turn
                # ends the agent with nothing done — this is what left
                # background sub-blocks empty. Push back and let it retry.
                if msg.get("stop_reason") == "max_tokens" and not text.strip():
                    truncated += 1
                    print(f"[{self.name}] reply hit the {MAX_OUTPUT_TOKENS}-token "
                          f"output cap with no tool call "
                          f"({truncated}/{MAX_TRUNCATION_RETRIES})")
                    if truncated > MAX_TRUNCATION_RETRIES:
                        raise RuntimeError(
                            f"{self.name}: {truncated} consecutive replies hit the "
                            f"{MAX_OUTPUT_TOKENS}-token output cap without emitting "
                            f"a tool call. Raise ANTHROPIC_MAX_TOKENS.")
                    msgs.append({"role": "assistant",
                                 "content": [{"type": "text", "text": "(truncated)"}]})
                    msgs.append({"role": "user", "content": [{"type": "text", "text":
                        "Your previous reply hit the output-token limit before any "
                        "tool call was emitted. Do not plan or explain: reply with "
                        "the single next tool call only, splitting the work into a "
                        "smaller batch if needed."}]})
                    continue
                # keep the final turn so a later round can continue this conversation
                msgs.append({"role": "assistant",
                             "content": [{"type": "text", "text": text.strip() or "(done)"}]})
                return _Response([_Block("text", text=text)], self.model, "end_turn")
            truncated = 0

            # record the assistant turn verbatim so tool_result can reference ids
            assistant_blocks: List[Dict] = []
            if msg.get("content"):
                assistant_blocks.append({"type": "text", "text": msg["content"]})
            results: List[Dict] = []
            for tc in tool_calls:
                fn_name = tc["name"]
                raw_args = tc.get("arguments") or "{}"
                bad_json = False
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    bad_json = True
                    args = {}
                assistant_blocks.append({
                    "type": "tool_use", "id": tc["id"], "name": fn_name,
                    "input": args if isinstance(args, dict) else {}})

                if bad_json or not isinstance(args, dict):
                    # Don't silently run the tool with empty args — tell the model
                    # its arguments were malformed so it can re-issue the call.
                    results.append({
                        "type": "tool_result", "tool_use_id": tc["id"],
                        "content": self._tool_result_to_str(
                            f"ERROR: could not parse tool arguments as a JSON "
                            f"object for '{fn_name}'. Re-issue the call with valid "
                            f"JSON arguments. Received: {str(raw_args)[:300]}")})
                    continue
                try:
                    result = self.execute_tool(fn_name, args)
                except Exception as exc:  # keep the loop alive on tool errors
                    import traceback
                    result = f"Tool '{fn_name}' raised: {exc}\n{traceback.format_exc()[:1500]}"
                results.append({"type": "tool_result", "tool_use_id": tc["id"],
                                "content": self._tool_result_content(result)})

                # Deterministic early-stop: once a validation tool reports a
                # successful, fully-connected map there is nothing left to gain
                # from another LLM round-trip. Subclasses opt in via
                # _early_stop_code(); default is no early stop.
                early = self._early_stop_code(fn_name, result)
                if early is not None:
                    # close the turn (every tool_use needs its tool_result) so the
                    # history stays valid for a continued conversation
                    msgs.append({"role": "assistant", "content": assistant_blocks})
                    msgs.append({"role": "user", "content": results})
                    msgs.append({"role": "assistant",
                                 "content": [{"type": "text", "text": early}]})
                    return _Response([_Block("text", text=early)],
                                     self.model, "end_turn")

            msgs.append({"role": "assistant", "content": assistant_blocks})
            # all tool results for one assistant turn go in a single user turn
            msgs.append({"role": "user", "content": results})

        print(f"[{self.name}] pipeline iteration limit reached")
        return None

    def _early_stop_code(self, fn_name, result):
        """Hook: return a final text block (fenced code) to end the run early,
        or None to continue. Default: never early-stop."""
        return None

    def execute_tool(self, tool_name, args):
        raise NotImplementedError

    # ── casting helpers  ──────────────────────
    # Eight agents call cast_args() at the top of execute_tool(); models often
    # emit "3" or "true" for typed params, so this normalises them.
    def auto_cast(self, value):
        if not isinstance(value, str):
            return value
        v = value.strip()
        if v.lower() in ("true", "false"):
            return v.lower() == "true"
        if v.lower() == "none":
            return None
        try:
            return int(v)
        except ValueError:
            pass
        try:
            return float(v)
        except ValueError:
            pass
        return v

    def cast_args(self, args: dict):
        return {k: self.auto_cast(v) for k, v in args.items()}
