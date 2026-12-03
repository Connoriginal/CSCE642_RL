"""Draft: pinned RAGEN map preparation. Requires isolated resolved dependencies.

This module avoids RAGEN's eager imports of unrelated environments; no code is
reimplemented. Never load it in a process already using another RAGEN checkout.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import random
from pathlib import Path
import subprocess
import sys
import types
from functools import lru_cache

PIN = "9d021fc782a4a9e8e047f13c1cd706b32f16d8f2"
CONFIGS = {
    "frozen_lake": {"size": 4, "p": 0.9, "success_rate": 0.8,
                    "is_slippery": True, "render_mode": "text", "observation_format": "grid"},
    "sokoban": {"dim_room": [6, 6], "num_boxes": 1, "max_steps": 100,
                "search_depth": 10, "render_mode": "text", "observation_format": "grid"},
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@lru_cache(maxsize=4)
def load_classes(root, kind):
    root = Path(root).resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise ValueError(f"RAGEN revision mismatch: {revision}")
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--", "ragen"], text=True).strip():
        raise ValueError("RAGEN sources must be clean")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Start Python with PYTHONHASHSEED=0")
    for name, relative in [("ragen", "ragen"), ("ragen.env", "ragen/env"),
                           (f"ragen.env.{kind}", f"ragen/env/{kind}")]:
        path = str(root / relative)
        if name in sys.modules:
            if list(getattr(sys.modules[name], "__path__", [])) != [path]:
                raise RuntimeError(f"Conflicting package already loaded: {name}")
        else:
            module = types.ModuleType(name)
            module.__path__ = [path]
            sys.modules[name] = module
    prefix = "FrozenLake" if kind == "frozen_lake" else "Sokoban"
    env_class = getattr(importlib.import_module(f"ragen.env.{kind}.env"), prefix + "Env")
    config_class = getattr(importlib.import_module(f"ragen.env.{kind}.config"), prefix + "EnvConfig")
    return env_class, config_class


def state(env, kind):
    if kind == "frozen_lake":
        return {"desc": [b"".join(row).decode() for row in env.desc], "player": int(env.s)}
    return {"room_fixed": env.room_fixed.tolist(), "room_state": env.room_state.tolist()}


def make_env(root, kind, config, seed):
    env_class, config_class = load_classes(root, kind)
    config = dict(config)
    if "dim_room" in config:
        config["dim_room"] = tuple(config["dim_room"])
    if kind == "frozen_lake":
        config["map_seed"] = seed
    env = env_class(config_class(**config))
    observation = env.reset(seed=seed)
    return env, observation


def symmetry_group(snapshot, kind, config):
    if kind == "frozen_lake":
        grids = {"desc": [list(row) for row in snapshot["desc"]]}
        size = len(grids["desc"])
        player = [[0] * size for _ in range(size)]
        player[snapshot["player"] // size][snapshot["player"] % size] = 1
        grids["player"] = player
    else:
        grids = {k: snapshot[k] for k in ("room_fixed", "room_state")}
    variants = []
    for flip in (False, True):
        for turns in range(4):
            transformed = {}
            for key, grid in grids.items():
                value = [row[::-1] if flip else list(row) for row in grid]
                for _ in range(turns):
                    value = [list(row) for row in zip(*value[::-1])]
                transformed[key] = value
            variants.append(canonical(transformed))
    return digest({"kind": kind, "config": config, "canonical_geometry": min(variants)})


def validate_solvable(env, kind):
    if kind == "frozen_lake":
        from ragen.env.frozen_lake.utils import is_valid
        if not is_valid([list(row) for row in state(env, kind)["desc"]], env.desc.shape[0]):
            raise RuntimeError("Generated lake has no start-to-goal path")
        return {"solvable": True, "method": "upstream_is_valid", "shortest_path_length": None}
    from ragen.env.sokoban.utils import get_shortest_action_path
    solution = get_shortest_action_path(env.room_fixed, env.room_state, MAX_DEPTH=100)
    if not solution:
        raise RuntimeError("Generated Sokoban has no nonempty solution within 100 steps")
    return {"solvable": True, "method": "upstream_bfs", "shortest_path_length": len(solution)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ragen-root", required=True)
    parser.add_argument("--kind", choices=CONFIGS, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-candidates", type=int, default=1000000)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    config = CONFIGS[args.kind]
    seen, selected, duplicate_count, errors = set(), [], 0, 0
    # Test/dev are allocated first. Identical initial states never cross splits.
    # This intentionally samples unique states, not the original IID seed distribution.
    with (output / "generation_audit.jsonl").open("x") as audit:
        for seed in range(args.max_candidates):
            env = None
            try:
                env, observation = make_env(args.ragen_root, args.kind, config, seed)
                snapshot = state(env, args.kind)
                key = digest({"kind": args.kind, "config": config, "state": snapshot})
                group = symmetry_group(snapshot, args.kind, config)
                if group in seen:
                    duplicate_count += 1
                    audit.write(canonical({"seed": seed, "status": "duplicate", "map_hash": key, "source_group": group}) + "\n")
                    continue
                evidence = validate_solvable(env, args.kind)
                seen.add(group)
                n = len(selected)
                split = "unassigned"
                # The transition seed equals map seed in upstream reset. Do not claim
                # independent map/transition seeding without a reviewed extension.
                selected.append({"task_id": f"{args.kind}:{key}", "split": split,
                    "kind": args.kind, "map_hash": key, "source_group": group, "solvability": evidence, "seed": seed,
                    "transition_seed": seed, "config": config, "state": snapshot,
                    "observation": observation, "ragen_revision": PIN})
                audit.write(canonical({"seed": seed, "status": "selected", "map_hash": key, "split": split}) + "\n")
                if len(selected) % 500 == 0:
                    print(args.kind, len(selected), "unique symmetry groups", flush=True)
                if len(selected) == 6000:
                    break
            except Exception as exc:
                errors += 1
                audit.write(canonical({"seed": seed, "status": "error", "error": repr(exc)}) + "\n")
                # Dependency and systematic errors must not silently become exclusions.
                raise
            finally:
                if env is not None:
                    env.close()
    if len(selected) != 6000:
        raise RuntimeError(f"Only {len(selected)} unique states; incomplete output preserved")
    random.Random(42).shuffle(selected)
    for i, row in enumerate(selected):
        row["split"] = "test" if i < 500 else "dev" if i < 1000 else "train"
    files = {}
    for split in ("train", "dev", "test"):
        path = output / f"{split}.jsonl"
        with path.open("x") as stream:
            for row in selected:
                if row["split"] == split:
                    stream.write(canonical(row) + "\n")
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    versions = {}
    for package in ("numpy", "gym", "gymnasium", "gym-sokoban", "matplotlib", "omegaconf"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    manifest = {"ragen_revision": PIN, "kind": args.kind, "config": config,
        "counts": {"train": 5000, "dev": 500, "test": 500}, "candidate_count": seed + 1,
        "split_seed": 42, "duplicates": duplicate_count, "errors": errors, "versions": versions,
        "python": sys.version, "files": files, "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitation": "Initial states are grouped under all eight square rotations/reflections; one representative per group. Unique-state sampling changes the seed distribution. Solvability is checked with pinned upstream helpers; stochastic lake success is not guaranteed."}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
