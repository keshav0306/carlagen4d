"""
CARLAGen4D: end-to-end pipeline. One prompt in, one CARLA scenario out.

Stages
  1. Map generation       LayoutAgent writes a layout-DSL program, compiled to OpenDRIVE  -> map.xodr  [no CARLA]
  2. Road graph           map loaded into CARLA, global route planner built
  3. Background dressing  asset placement plan per free block
  4. Foreground agents    actor placement and trajectories, executed in CARLA
  (5. Composition/render  optional)

All LLM calls go through llm_backend (anthropic_agent).
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional



# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — map generation (no CARLA)
# ─────────────────────────────────────────────────────────────────────────────
def generate_map(prompt: str, out_dir: str) -> Dict[str, Any]:
    """Stage 1: LayoutAgent. Writes map_layout.py (the program), map.xodr, map.png and
    layout_agent/ (attempt images, result.json). A map that still has compile errors is
    not handed to CARLA."""
    from layout_agent import LayoutAgent
    os.makedirs(out_dir, exist_ok=True)
    print(f"[stage 1/4] Map generation (LayoutAgent) for: {prompt[:80]!r}")
    agent = LayoutAgent(out_dir=os.path.join(out_dir, "layout_agent"))
    res = agent.design(prompt)
    net = agent.net
    if net is None or not agent.code:
        raise RuntimeError(f"LayoutAgent produced no map ({res.get('stop_reason') or 'no program compiled'})")
    if net.errors:
        raise RuntimeError(f"LayoutAgent's last map still has {len(net.errors)} compile error(s): "
                           + "; ".join(f"{d['where']}: {d['message']}" for d in net.errors[:3]))
    if not res.get("finished"):
        print(f"[stage 1/4] LayoutAgent did not call finish ({res.get('stop_reason')}); "
              f"using its last clean map ({len(net.warnings)} warning(s))")
    xodr_path = os.path.join(out_dir, "map.xodr")
    net.export_xodr(xodr_path)
    with open(os.path.join(out_dir, "map_layout.py"), "w") as fh:
        fh.write(agent.code)
    try:
        net.render_to_file(os.path.join(out_dir, "map.png"))
    except Exception as exc:
        print(f"[stage 1/4] map render skipped: {exc}")
    print(f"[stage 1/4] map.xodr written -> {xodr_path} ({res.get('runs')} compile(s), "
          f"{res.get('output_tokens')} output tokens, effort {res.get('effort')})")
    signals = _add_map_signals(xodr_path)
    return {"code": agent.code, "critique": res.get("summary") or "", "net": net, "xodr_path": xodr_path,
            "map_agent": "layout", "layout_result": {k: v for k, v in res.items() if k != "log"},
            "signals": signals}


def _add_map_signals(xodr_path: str) -> Optional[Dict[str, Any]]:
    """Deterministic lane markings (xodr_markings) and traffic lights / stop / yield signs at the
    map's junctions (xodr_signals). MAP_SIGNALS=0 turns both off. The untouched map is kept as
    map_nosignals.xodr."""
    if os.environ.get("MAP_SIGNALS", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        import shutil as _shutil
        from xodr_signals import add_signals_file
        from xodr_markings import apply_markings_file
        _shutil.copy(xodr_path, os.path.join(os.path.dirname(xodr_path), "map_nosignals.xodr"))
        marks = apply_markings_file(xodr_path)          # lane lines first, then speed limits, then signals
        from xodr_markings import apply_speed_limits
        _txt, speeds = apply_speed_limits(open(xodr_path).read())
        with open(xodr_path, "w") as fh:
            fh.write('<?xml version="1.0" encoding="UTF-8"?>\n' + _txt)
        summary = add_signals_file(xodr_path)
        summary["markings"] = marks
        summary["speed_limits"] = speeds
        with open(os.path.join(os.path.dirname(xodr_path), "map_signals.json"), "w") as fh:
            json.dump(summary, fh, indent=1)
        print(f"[stage 1/4] signals: {summary['traffic_lights']} traffic light(s), {summary['stop_signs']} stop sign(s), "
              f"{summary['yield_signs']} yield sign(s)")
        return {k: v for k, v in summary.items() if k not in ("junctions",)}
    except Exception as exc:
        print(f"[stage 1/4] signals skipped: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# ONLINE pipeline — CARLA server used throughout
# ─────────────────────────────────────────────────────────────────────────────
def run_online(prompt: str, out_dir: str,
               render: bool = False, render_steps: int = 100,
               map_prompt: Optional[str] = None,
               background_prompt: Optional[str] = None,
               foreground_prompt: Optional[str] = None) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    result: Dict[str, Any] = {"mode": "online", "prompt": prompt, "out_dir": out_dir, "map_agent": "layout"}
    map_prompt = map_prompt or prompt
    background_prompt = background_prompt or prompt
    foreground_prompt = foreground_prompt or prompt
    result["stage_prompts"] = {
        "map": map_prompt,
        "background": background_prompt,
        "foreground": foreground_prompt,
    }

    # Stage 1 — map (no CARLA needed even in online mode).
    # Optional REUSE_XODR lets us reuse a known-good map (with free loops) instead
    # of regenerating a possibly loop-free topology.
    reuse_xodr = os.environ.get("REUSE_XODR")
    if reuse_xodr and os.path.isfile(reuse_xodr):
        import shutil as _shutil
        dst = os.path.join(out_dir, "map.xodr")
        if os.path.abspath(reuse_xodr) != os.path.abspath(dst):
            _shutil.copy(reuse_xodr, dst)
        print(f"[stage 1/4] Reusing existing map.xodr -> {dst}")
        result["xodr_path"] = dst
    else:
        m = generate_map(map_prompt, out_dir)
        result["xodr_path"] = m["xodr_path"]
        if m.get("layout_result"):
            result["layout_agent"] = m["layout_result"]

    # Stage 2 — start CARLA, load map, build GRP (needs server)
    import carla  # noqa: F401
    from carla_manager import CARLAManager, CARLAConfig
    from agents.navigation.global_route_planner import GlobalRoutePlanner

    print("[stage 2/4] Connecting to CARLA, loading map, building GRP…")
    cfg = CARLAConfig(host=os.environ.get("CARLA_HOST", "localhost"),
                      port=int(os.environ.get("CARLA_PORT", "2000")),
                      timeout=float(os.environ.get("CARLA_TIMEOUT", "600")))
    mgr = CARLAManager(cfg)
    if not mgr.connect(town_name=None):
        raise RuntimeError(
            f"Failed to connect to CARLA at {cfg.host}:{cfg.port}"
        )
    if not mgr.load_opendrive_map(result["xodr_path"]):
        raise RuntimeError(
            f"CARLA failed to load generated OpenDRIVE map: {result['xodr_path']}"
        )
    grp = GlobalRoutePlanner(mgr.world.get_map(), sampling_resolution=2.0)
    with open(os.path.join(out_dir, "compressed_graph.json"), "w") as fh:
        json.dump(grp.compressed_graph, fh, indent=2)

    # Stage 3 — background dressing (needs server)
    print("[stage 3/4] Background sub-block asset placement…")
    bg = _run_background_online(mgr, grp, background_prompt, out_dir)
    result["background"] = bg
    if os.environ.get("REQUIRE_FULL_PIPELINE") == "1" and bg.get("status") != "ok":
        raise RuntimeError(f"Background stage failed: {bg.get('reason', bg)}")

    # Stage 4 — foreground trajectories (needs server)
    print("[stage 4/4] Foreground dynamic-agent trajectories…")
    fg = _run_foreground_online(mgr, grp, foreground_prompt, out_dir)
    result["foreground"] = fg
    if os.environ.get("REQUIRE_FULL_PIPELINE") == "1" and fg.get("status") != "ok":
        raise RuntimeError(f"Foreground stage failed: {fg.get('reason', fg)}")

    # Stage 5 (optional) — render the simulation to video using the pipeline's
    # OWN CARLAManager renderer. Requires the server to be GPU-rendering
    # (launched with -RenderOffScreen -vulkan; a -nullrhi server yields blank
    # frames). Reuses the already-connected map/world.
    if render:
        result["render"] = _render_online(mgr, out_dir, fg, render_steps)
        if (os.environ.get("REQUIRE_FULL_PIPELINE") == "1"
                and result["render"].get("status") != "ok"):
            raise RuntimeError(
                f"Render stage failed: {result['render'].get('reason', result['render'])}"
            )

    _write_manifest(out_dir, result)
    mgr.cleanup()
    return result


def _render_online(mgr, out_dir: str, fg: Dict[str, Any],
                   render_steps: int) -> Dict[str, Any]:
    """Render the generated scene to an mp4 on the already-connected manager."""
    fg_json = fg.get("foreground_json") if isinstance(fg, dict) else None
    if not fg_json or not os.path.exists(fg_json):
        return {"status": "skipped", "reason": "no foreground.json to render"}
    try:
        import json as _json
        from scenario_pipeline import _deserialize_trajectory
        print(f"[stage 5] Rendering simulation ({render_steps} steps)…")
        with open(fg_json, "r", encoding="utf-8", errors="replace") as fh:
            agents_json = _json.load(fh)
        carla_map = mgr.world.get_map()
        for agent in agents_json.get("agents", []):
            if agent.get("trajectory"):
                agent["trajectory"] = _deserialize_trajectory(
                    agent["trajectory"], carla_map)
        render_dir = os.path.join(out_dir, "render")
        os.makedirs(render_dir, exist_ok=True)
        glb_assets = getattr(mgr, "glb_assets", None)
        try:                                     # lane-marking paint for the Blender composite
            from road_marks import build_road_marks
            mgr.road_marks = build_road_marks(carla_map)
        except Exception as exc:
            print(f"[stage 5] road marks skipped: {exc}")
        if glb_assets:
            # Decoupled renderer: sim → single batched Blender pass → in-process
            # composite. Much faster than launching Blender per frame. Set
            # RENDER_PERFRAME=1 to force the legacy per-frame renderer.
            print(f"[stage 5] Compositing {len(glb_assets)} background GLB asset(s) "
                  f"onto front frames via Blender…")
            if os.environ.get("RENDER_PERFRAME") == "1":
                results = mgr.render_composited_from_agents_json(
                    agents_json=agents_json, output_dir=render_dir,
                    num_steps=render_steps, wait_time=0.1)
            else:
                results = mgr.render_composited_decoupled(
                    agents_json=agents_json, output_dir=render_dir,
                    num_steps=render_steps, wait_time=0.1)
        else:
            results = mgr.render_sequence_from_agents_json(
                agents_json=agents_json, output_dir=render_dir,
                num_steps=render_steps, wait_time=0.1)
        video = os.path.join(render_dir, "render_output.mp4")
        mgr.render_video(results, video, fps=15)
        print(f"[stage 5] render -> {video}")
        return {"status": "ok", "video": video, "frames": len(results),
                "render_dir": render_dir}
    except Exception as exc:
        return {"status": "skipped", "reason": str(exc)}


def _run_background_online(mgr, grp, prompt: str, out_dir: str) -> Dict[str, Any]:
    """Faithful background stage using the CARLA-coupled sub-block planner.

    Closed road loops (blocks) are designed as before. With periphery planning on (default;
    BG_PERIPHERY=0 turns it off) the land within BG_PERIPHERY_DEPTH metres of the roads is
    also cut into plots and designed, so maps without loops get a background and views out
    of the network are not empty. MIN_BACKGROUND_LOOPS still requires block loops when set
    (default: 1 without periphery planning, 0 with it)."""
    try:
        from bg_asset_carla import run_subblock_pipeline
        import bg_periphery
        loops = grp.find_free_loops()
        periphery_on = bg_periphery.enabled()
        minimum = int(os.environ.get("MIN_BACKGROUND_LOOPS", "0" if periphery_on else "1"))
        if len(loops) < minimum:
            return {
                "status": "skipped",
                "reason": f"found {len(loops)} free loops; required {minimum}",
            }
        bg_dir = os.path.join(out_dir, "background")
        os.makedirs(bg_dir, exist_ok=True)
        plots = []
        if periphery_on:
            cmap = mgr.world.get_map()
            plots = bg_periphery.periphery_plots(cmap, loops, prompt=prompt)
            with open(os.path.join(bg_dir, "periphery_plots.json"), "w") as fh:
                json.dump([{k: v for k, v in p.items() if k != "brief"} for p in plots], fh, indent=1)
            try:
                bg_periphery.debug_png(cmap, plots, loops, os.path.join(bg_dir, "periphery_plots.png"))
            except Exception as exc:
                print(f"[stage 3/4] periphery debug image skipped: {exc}")
            print(f"[stage 3/4] {len(loops)} block loop(s), {len(plots)} periphery plot(s) "
                  f"({sum(p['placer'] == 'designer' for p in plots)} designer, "
                  f"{sum(p['placer'] == 'procedural' for p in plots)} procedural)")
        if not loops and not plots:
            return {"status": "skipped", "reason": "no block loops and no periphery plots"}
        result = run_subblock_pipeline(mgr, loops, prompt, output_dir=bg_dir, extra_plots=plots)
        summary = result["summary"]
        accepted = int(summary.get("num_block_loops", summary["num_loops"]))
        if accepted < minimum:
            return {
                "status": "skipped",
                "reason": (
                    f"found {accepted} road-free buildable loops after clipping; "
                    f"required {minimum}"
                ),
            }
        with open(os.path.join(out_dir, "background_summary.json"), "w") as fh:
            json.dump({"num_loops": accepted, "num_periphery_plots": summary.get("num_periphery_plots", 0),
                       "num_plots": summary["num_loops"]}, fh, indent=2, default=str)
        return {"status": "ok", "background_dir": bg_dir, "num_loops": accepted,
                "num_periphery_plots": summary.get("num_periphery_plots", 0)}
    except Exception as exc:
        return {"status": "skipped", "reason": str(exc)}


def _run_foreground_online(mgr, grp, prompt: str, out_dir: str) -> Dict[str, Any]:
    """Faithful foreground stage using the placement + trajectory orchestrator."""
    try:
        from scenario_pipeline import ScenarioOrchestrator

        orch = ScenarioOrchestrator(mgr.world, mgr.world.get_map(), grp)
        out = os.path.join(out_dir, "foreground.json")
        agent_dict = orch.run(prompt, output_path=out)
        n = len(agent_dict.get("agents", [])) if isinstance(agent_dict, dict) else 0
        return {"status": "ok", "foreground_json": out, "num_agents": n}
    except Exception as exc:
        return {"status": "skipped", "reason": str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
def _write_manifest(out_dir: str, result: Dict[str, Any]) -> None:
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(result, fh, indent=2, default=str)
    print(f"[done] manifest -> {os.path.join(out_dir, 'manifest.json')}")


def run(prompt: str, out_dir: str = "outputs/run",
        render: bool = False, render_steps: int = 100,
        map_prompt: Optional[str] = None,
        background_prompt: Optional[str] = None,
        foreground_prompt: Optional[str] = None) -> Dict[str, Any]:
    return run_online(prompt, out_dir, render=render, render_steps=render_steps,
                      map_prompt=map_prompt, background_prompt=background_prompt,
                      foreground_prompt=foreground_prompt)
