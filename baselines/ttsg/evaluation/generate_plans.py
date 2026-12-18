#!/usr/bin/env python3
"""Generate one resumable TTSG plan for each authoritative prompt."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
TTSG_ROOT = HERE.parent
UPSTREAM = TTSG_ROOT / "upstream"
REPO_ROOT = TTSG_ROOT.parents[1]
DEFAULT_MANIFEST = (
    REPO_ROOT
    / "baselines/ttsg/evaluation/prompt_manifest.json"
)
MODEL = "claude-sonnet-5"
SEED = 0

sys.path.insert(0, str(UPSTREAM))
from text_to_scene import create_seed, text_to_scene  # noqa: E402

from chat_client import ChatClient, api_key  # noqa: E402


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-retry", type=int, default=3)
    parser.add_argument("--request-timeout", type=int, default=300)
    parser.add_argument("--prompt-id", action="append")
    parser.add_argument("--retry-failures", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = arguments()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    mappings = manifest.get("mappings") or manifest["prompts"]
    if len(mappings) != 100:
        raise ValueError(f"Expected 100 manifest mappings, found {len(mappings)}")
    if args.max_retry < 1:
        raise ValueError("--max-retry must be at least 1")
    selected = set(args.prompt_id or [])
    rows = [row for row in mappings if not selected or row["prompt_id"] in selected]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    auth_token = None

    def record(status: dict) -> None:
        summary.append(status)
        atomic_json(
            args.output / "generation_summary.json",
            {
                "denominator": len(mappings),
                "selected": len(rows),
                "processed": len(summary),
                "rows": summary,
            },
        )

    for row in rows:
        prompt_id = row["prompt_id"]
        prompt_dir = args.output / prompt_id
        output_path = prompt_dir / "agent_output.json"
        if output_path.exists():
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            if existing.get("success") or not args.retry_failures:
                record(
                    {
                        "prompt_id": prompt_id,
                        "success": bool(existing.get("success")),
                        "status": "resumed",
                    }
                )
                continue

        prompt_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            **row,
            "authoritative_manifest": str(args.manifest.resolve()),
            "seed": SEED,
            "requested_model": MODEL,
            "temperature": 0.9,
        }
        atomic_json(prompt_dir / "prompt_metadata.json", metadata)
        create_seed(SEED)
        started = time.monotonic()
        try:
            if auth_token is None:
                auth_token = api_key()
            client = ChatClient(
                prompt_dir / "generation_provenance.jsonl",
                timeout_seconds=args.request_timeout,
                auth_token=auth_token,
            )
            result = text_to_scene(
                input_prompt=row["prompt"],
                model_name=MODEL,
                plan_only=True,
                save_dir=str(prompt_dir),
                return_ego=True,
                max_retry=args.max_retry,
                chat_client=client,
            )
            status = {
                "prompt_id": prompt_id,
                "success": bool(result["success"]),
                "status": "completed" if result["success"] else "generation_failed",
                "latency_seconds": time.monotonic() - started,
            }
        except Exception as error:
            status = {
                "prompt_id": prompt_id,
                "success": False,
                "status": "generation_exception",
                "latency_seconds": time.monotonic() - started,
                "error": f"{type(error).__name__}: {error}",
            }
            atomic_json(
                output_path,
                {
                    "success": False,
                    "exception": status["error"],
                    "analysis": None,
                    "retreival": None,
                    "planning": None,
                },
            )
        atomic_json(prompt_dir / "generation_status.json", status)
        record(status)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
