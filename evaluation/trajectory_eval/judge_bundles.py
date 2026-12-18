#!/usr/bin/env python3
"""Judge successful common-format rollouts with Claude Sonnet 5."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Judge transport. Default: the Anthropic Messages API (ANTHROPIC_API_KEY).
# Setting JUDGE_ENDPOINT to an OpenAI-compatible chat/completions URL selects that path
# instead (key from OPENAI_API_KEY).
_DEFAULT_ENDPOINT = os.environ.get("ANTHROPIC_BASE", "https://api.anthropic.com").rstrip("/") + "/v1/messages"
ENDPOINT = os.environ.get("JUDGE_ENDPOINT", "").strip() or _DEFAULT_ENDPOINT
_IS_ANTHROPIC = ENDPOINT.rstrip("/").endswith("/v1/messages")
MODEL = os.environ.get("JUDGE_MODEL", "claude-sonnet-5")
MOTION_SYSTEM = """You are an expert autonomous-driving evaluator. Given a
road-aware bird's-eye-view plot, the scenario prompt, and agent motion
descriptions, assign each listed agent a Motion Fidelity Score from 1 to 5.
5 perfectly matches; 4 mostly matches; 3 partially matches; 2 weakly matches;
1 contradicts or omits the requested behavior. Focus on turns, crossing,
braking/stopping, speed profiles, lane changes, weaving, and actor relations.
Return only JSON with keys analysis, scores (a list of agent_id, score,
rationale objects), and average_score."""
GEOMETRY_SYSTEM = """You are an expert autonomous-driving road-scene evaluator.
Given a road-aware bird's-eye-view plot and prompt, score Road Geometry
Consistency from 1 to 5. Assess road type, lane/junction structure, geometric
constraints, and actor placement. Return only JSON with keys analysis, score,
and rationale."""


def token() -> str:
    name = "ANTHROPIC_API_KEY" if _IS_ANTHROPIC else "OPENAI_API_KEY"
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"No judge credential: set {name}")
    return value


def _anthropic_request(auth: str, system: str, text: str, image: str) -> dict:
    """Same judgement over the Messages API.

    The image arrives as a data: URI shaped for chat/completions; Anthropic
    wants an explicit base64 source block instead.
    """
    system_blocks = [{"type": "text", "text": system}]

    header, _, payload = image.partition(",")
    # str.removeprefix is 3.9+; this module also runs under the py3.8 CARLA env.
    media_type = header.split(";")[0]
    if media_type.startswith("data:"):
        media_type = media_type[len("data:"):]
    media_type = media_type or "image/png"
    body = {
        "model": MODEL,
        "max_tokens": 3000,
        # The documented protocol judges at temperature 0, but the Messages API
        # rejects `temperature` for this model ("deprecated for this model"), so
        # it is omitted here. Record this when comparing against judgements made
        # through the chat/completions backend.
        "system": system_blocks,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image", "source": {"type": "base64",
                                         "media_type": media_type,
                                         "data": payload}},
        ]}],
    }
    headers = {
        "x-api-key": auth,
        "anthropic-version": os.environ.get("ANTHROPIC_VERSION", "2023-06-01"),
        "content-type": "application/json",
    }
    last = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                ENDPOINT, data=json.dumps(body).encode(), headers=headers,
                method="POST")
            with urllib.request.urlopen(req, timeout=300) as response:
                result = json.loads(response.read())
            content = "".join(b.get("text", "") for b in result.get("content", [])
                              if b.get("type") == "text").strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0]
            return {
                "model": result.get("model", MODEL),
                "raw_content": content,
                "parsed": json.loads(content),
                "usage": result.get("usage", {}),
            }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError,
                KeyError, IndexError, json.JSONDecodeError) as error:
            last = str(error)
            if isinstance(error, urllib.error.HTTPError):
                last = f"HTTP {error.code}: {error.read().decode(errors='ignore')[:500]}"
                if error.code not in {429, 500, 502, 503, 529}:
                    break
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(last)


def request(auth: str, system: str, text: str, image: str) -> dict:
    if _IS_ANTHROPIC:
        return _anthropic_request(auth, system, text, image)
    body = {
        "model": MODEL, "temperature": 0, "max_tokens": 3000, "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": image}},
            ]},
        ],
    }
    headers = {
        "Authorization": "Bearer " + auth,
        "Content-Type": "application/json",
    }
    last = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                ENDPOINT, data=json.dumps(body).encode(), headers=headers, method="POST"
            )
            with urllib.request.urlopen(req, timeout=300) as response:
                result = json.loads(response.read())
            content = result["choices"][0]["message"]["content"].strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0]
            return {
                "model": result.get("model", MODEL),
                "raw_content": result["choices"][0]["message"]["content"],
                "parsed": json.loads(content),
                "usage": result.get("usage", {}),
            }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError,
                KeyError, IndexError, json.JSONDecodeError) as error:
            last = str(error)
            if isinstance(error, urllib.error.HTTPError):
                last = f"HTTP {error.code}: {error.read().decode(errors='ignore')[:500]}"
                if error.code not in {429, 500, 502, 503, 529}:
                    break
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(last)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rows = [
        row for row in json.loads(args.metrics.read_text())["per_prompt"]
        if row["status"] == "ok"
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    auth = token()

    def judge(row: dict) -> Path:
        output = args.output_dir / f"{row['prompt_id']}.json"
        if output.exists():
            return output
        content = Path(row["bev_image"]).read_bytes()
        image = "data:image/png;base64," + base64.b64encode(content).decode("ascii")
        context = {
            "prompt_id": row["prompt_id"],
            "scenario_prompt": row["prompt"],
            "agents": row["actors_evaluated"],
            "collision": {
                "overall": row["overall_collision"],
                "ego_actor": row["ego_actor_collision"],
                "actor_actor": row["actor_actor_collision"],
            },
            "heading_discontinuity_rate": row["heading_discontinuity_rate"],
        }
        expected = {actor["agent_id"] for actor in row["actors_evaluated"]}
        for attempt in range(3):
            motion = request(auth, MOTION_SYSTEM, json.dumps(context, indent=2), image)
            scores = motion["parsed"].get("scores", [])
            returned = {item.get("agent_id") for item in scores}
            values = [float(item["score"]) for item in scores]
            if returned == expected and values and all(1 <= value <= 5 for value in values):
                motion["parsed"]["average_score"] = sum(values) / len(values)
                break
            if attempt == 2:
                raise ValueError(f"{row['prompt_id']} invalid motion judgment")
        geometry = request(auth, GEOMETRY_SYSTEM, json.dumps({
            "prompt_id": row["prompt_id"],
            "scenario_prompt": row["prompt"],
            "map_name": row["map_name"],
        }, indent=2), image)
        score = float(geometry["parsed"]["score"])
        if not 1 <= score <= 5:
            raise ValueError(f"{row['prompt_id']} invalid geometry score {score}")
        geometry["parsed"]["score"] = score
        output.write_text(json.dumps({
            "prompt_id": row["prompt_id"], "model_requested": MODEL,
            "temperature": 0, "image_sha256": hashlib.sha256(content).hexdigest(),
            "motion": motion, "geometry": geometry,
        }, indent=2) + "\n")
        return output

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(judge, row) for row in rows]
        for future in as_completed(futures):
            print(f"Wrote {future.result()}")


if __name__ == "__main__":
    main()
