"""Minimal OpenAI-compatible chat/completions client used by the TTSG evaluation.

  LLM_CHAT_ENDPOINT  full chat/completions URL of any OpenAI-compatible endpoint
                     (default: Anthropic's OpenAI-compatible endpoint)
  LLM_API_KEY        key for that endpoint (falls back to ANTHROPIC_API_KEY)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Optional


ENDPOINT = os.environ.get("LLM_CHAT_ENDPOINT", "https://api.anthropic.com/v1/chat/completions")


def api_key() -> str:
    key = (os.environ.get("LLM_API_KEY") or os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Set LLM_API_KEY (or ANTHROPIC_API_KEY)")
    return key


def _namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value


class _Completions:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **body):
        return self.owner._create(body)


class _Chat:
    def __init__(self, owner):
        self.completions = _Completions(owner)


class ChatClient:
    """The subset of the OpenAI client interface used by TTSG."""

    def __init__(
        self,
        provenance_path: Path,
        timeout_seconds: int = 300,
        auth_token: Optional[str] = None,
    ):
        self.endpoint = ENDPOINT
        self.token = auth_token or api_key()
        self.provenance_path = provenance_path
        self.timeout_seconds = timeout_seconds
        self.chat = _Chat(self)
        provenance_path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, record: dict) -> None:
        with self.provenance_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _create(self, body: dict):
        payload = dict(body)
        payload.setdefault("stream", False)
        encoded = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": "Bearer " + self.token,
            "Content-Type": "application/json",
        }
        started_wall = time.time()
        started = time.monotonic()
        record = {
            "endpoint": self.endpoint,
            "started_at_unix": started_wall,
            "request": payload,
            "request_headers": {
                "Authorization": "Bearer [REDACTED]",
                "Content-Type": headers["Content-Type"],
            },
        }
        request = urllib.request.Request(
            self.endpoint,
            data=encoded,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw_text = response.read().decode("utf-8")
                status = response.status
            parsed = json.loads(raw_text)
            record.update(
                {
                    "success": True,
                    "http_status": status,
                    "latency_seconds": time.monotonic() - started,
                    "response_raw": raw_text,
                    "response": parsed,
                    "requested_model": payload.get("model"),
                    "response_model": parsed.get("model"),
                    "usage": parsed.get("usage", {}),
                }
            )
            self._append(record)
            return _namespace(parsed)
        except urllib.error.HTTPError as error:
            raw_text = error.read().decode("utf-8", errors="replace")
            record.update(
                {
                    "success": False,
                    "http_status": error.code,
                    "latency_seconds": time.monotonic() - started,
                    "response_raw": raw_text,
                    "error": f"HTTPError: {error}",
                }
            )
            self._append(record)
            raise
        except Exception as error:
            record.update(
                {
                    "success": False,
                    "latency_seconds": time.monotonic() - started,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            self._append(record)
            raise
