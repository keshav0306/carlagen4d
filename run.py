#!/usr/bin/env python3
"""
CARLAGen4D CLI — one prompt in, one simulation out.

Examples
--------
  # needs a running CARLA 0.9.15 server (CARLA_HOST / CARLA_PORT)
  python run.py --prompt "a busy 4-way intersection in a downtown grid" --out outputs/downtown

  # also render a simulation video (needs a GPU-rendering server: -RenderOffScreen -vulkan)
  python run.py --prompt "..." --render --render-steps 100 --out outputs/y
    # -> outputs/y/render/render_output.mp4

Environment
-----------
  ANTHROPIC_API_KEY  Anthropic API key
  ANTHROPIC_MODEL    LLM model id (default: claude-sonnet-5)
  CARLA_HOST/PORT    CARLA server address (default localhost:2000)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "carlagen4d"))


def main() -> int:
    ap = argparse.ArgumentParser(description="CARLAGen4D end-to-end pipeline")
    ap.add_argument("--prompt", required=True, help="natural-language scene description")
    ap.add_argument("--map-prompt", help="stage-specific road-network prompt")
    ap.add_argument("--background-prompt", help="stage-specific background-dressing prompt")
    ap.add_argument("--foreground-prompt", help="stage-specific dynamic-agent prompt")
    ap.add_argument("--out", default="outputs/run", help="output directory")
    ap.add_argument("--render", action="store_true",
                    help="render the simulation to an mp4 with the pipeline's own "
                         "CARLAManager (needs a GPU-rendering server: -RenderOffScreen -vulkan)")
    ap.add_argument("--render-steps", type=int, default=100,
                    help="number of simulation timesteps to render (default 100)")
    args = ap.parse_args()

    from pipeline import run
    result = run(prompt=args.prompt, out_dir=args.out,
                 render=args.render, render_steps=args.render_steps,
                 map_prompt=args.map_prompt,
                 background_prompt=args.background_prompt,
                 foreground_prompt=args.foreground_prompt)
    print("\n=== SUMMARY ===")
    for k, v in result.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
