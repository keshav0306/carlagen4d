#!/usr/bin/env python3
"""Build TTSG road caches one CARLA town per process, then merge them."""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

import networkx as nx

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / "upstream"
sys.path.insert(0, str(UPSTREAM))


def build(map_file: Path, cache_dir: Path, host: str, port: int) -> None:
    from scene_utils.scene_client import CarlaClient

    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ttsg-map-") as temporary:
        isolated = Path(temporary)
        shutil.copy2(str(map_file), str(isolated / map_file.name))
        client = CarlaClient(
            input_folder=str(isolated),
            host=host,
            port=port,
            use_cache=True,
            cache_dir=str(cache_dir),
        )
        client.destroy()
    if not (cache_dir / "graph.pkl").exists():
        raise RuntimeError(f"Cache was not written for {map_file}")


def merge(inputs: list[Path], output: Path) -> None:
    graphs = []
    junctions = {}
    for cache_dir in inputs:
        with (cache_dir / "graph.pkl").open("rb") as handle:
            graph, town_junctions = pickle.load(handle)
        graphs.append(graph)
        junctions.update(town_junctions)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "graph.pkl").open("wb") as handle:
        pickle.dump((nx.compose_all(graphs), junctions), handle)


def raw(map_folder: Path, output: Path) -> None:
    from graph.graph_manager import GraphManager

    manager = GraphManager(str(map_folder), use_cache=False)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "graph.pkl").open("wb") as handle:
        pickle.dump((manager.graph, manager.large_junction_dict), handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--map-file", type=Path, required=True)
    build_parser.add_argument("--cache-dir", type=Path, required=True)
    build_parser.add_argument("--host", default="127.0.0.1")
    build_parser.add_argument("--port", type=int, default=2000)
    merge_parser = subparsers.add_parser("merge")
    merge_parser.add_argument("--input", type=Path, action="append", required=True)
    merge_parser.add_argument("--output", type=Path, required=True)
    raw_parser = subparsers.add_parser("raw")
    raw_parser.add_argument("--map-folder", type=Path, required=True)
    raw_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build(args.map_file, args.cache_dir, args.host, args.port)
    elif args.command == "merge":
        merge(args.input, args.output)
    else:
        raw(args.map_folder, args.output)


if __name__ == "__main__":
    main()
