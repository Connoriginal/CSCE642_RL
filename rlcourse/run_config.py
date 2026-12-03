"""Verl overrides for one report run, from config/runs.json + config/models.json (never launches anything).

    python rlcourse/run_config.py <run_name> --out <overrides.json> [--validate]
    python rlcourse/run_config.py <run_name> --compare <recorded overrides.json> [--map OLD=NEW ...]

The base overrides come from mixed_config.overrides() (shared by every run); a registry entry only selects the
method, starting model, teacher, data and seed, plus the few documented variants:
  reward_fn   reward.custom_reward_function.name (compute_score_rlvr_fmt: format bonus for base-start runs)
  joint_coef  OPD + task reward in one loss: use_task_rewards=true, distillation_loss_coef=<coef>
  lr          actor learning rate (open-ended OPD runs with 5e-6)
Paths come from the environment (config/paths.env): RLC_ROOT, RLC_EXP, HF_HOME.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from mixed_config import overrides  # noqa: E402

LOGGER = "[console,wandb]"  # W&B runs offline (WANDB_MODE=offline in launch/train.sbatch)


def env(name):
    v = os.environ.get(name)
    if not v:
        raise SystemExit(f"${name} is not set: source config/paths.env first")
    return v


def model_path(key):
    m = json.loads((REPO / "config/models.json").read_text())[key]
    if "local" in m:
        return str(Path(env("RLC_ROOT")) / m["local"])
    org_name = m["hf"].replace("/", "--")
    return str(Path(env("HF_HOME")) / "hub" / f"models--{org_name}" / "snapshots" / m["revision"])


def registry():
    return {k: v for k, v in json.loads((REPO / "config/runs.json").read_text()).items() if not k.startswith("_")}


def run_dir(name, spec):
    return Path(env("RLC_EXP")) / spec["dir"] / name


def init_path(init):
    if init == "student":
        return model_path("student")
    if init == "base":
        return model_path("base")
    if init.startswith("export:"):
        return str(Path(env("RLC_EXP")) / "exports" / init.split(":", 1)[1])
    raise ValueError(f"unknown init {init!r}")


def build(name):
    reg = registry()
    if name not in reg:
        raise SystemExit(f"unknown run {name!r}; known: {', '.join(reg)}")
    s = reg[name]
    method = s["method"]
    if method == "opd" and "teacher" not in s:
        raise ValueError(f"{name}: OPD run without a teacher")
    o = overrides(method, Path(env("RLC_EXP")) / s["data"], run_dir(name, s), init_path(s["init"]),
                  model_path(s.get("teacher", "teacher_8b")), model_path("reward_model"),
                  seed=int(s.get("seed", 42)), logger=LOGGER)
    sets = {}
    if "lr" in s:
        sets["actor_rollout_ref.actor.optim.lr"] = str(s["lr"])
    if "reward_fn" in s:
        sets["reward.custom_reward_function.name"] = s["reward_fn"]
    if "joint_coef" in s:
        if method != "opd":
            raise ValueError(f"{name}: joint_coef needs method opd")
        sets["distillation.distillation_loss.use_task_rewards"] = "true"
    out = []
    for item in o:
        k = item.split("=", 1)[0]
        out.append(f"{k}={sets.pop(k)}" if k in sets else item)
    if sets:
        raise ValueError(f"{name}: keys not in the base overrides: {sorted(sets)}")
    if "joint_coef" in s:
        out.append(f"distillation.distillation_loss.distillation_loss_coef={s['joint_coef']}")
    return out


def as_dict(o):
    d = {}
    for item in o:
        k, v = item.split("=", 1)
        if k in d:
            raise ValueError(f"duplicate override {k}")
        d[k] = v
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out")
    ap.add_argument("--validate", action="store_true", help="compose with verl's Hydra config ($RLC_VERL_DIR) and "
                    "write <out>.resolved.yaml next to --out")
    ap.add_argument("--compare", help="recorded overrides.json to compare with (exit 1 on any difference)")
    ap.add_argument("--map", nargs="*", default=[], help="OLD=NEW string substitutions applied to --compare")
    ap.add_argument("--print-dir", action="store_true", help="print the run directory and exit")
    a = ap.parse_args()
    if a.print_dir:
        print(run_dir(a.run, registry()[a.run]))
        return
    o = build(a.run)
    mine = as_dict(o)
    if a.compare:
        text = Path(a.compare).read_text()
        for m in a.map:
            old, new = m.split("=", 1)
            text = text.replace(old, new)
        rec = {}
        for item in json.loads(text):  # recorded files may repeat a key; Hydra keeps the last one
            k, v = item.split("=", 1)
            rec[k] = v
        diff = {k: (rec.get(k), mine.get(k)) for k in sorted(set(rec) | set(mine)) if rec.get(k) != mine.get(k)}
        for k, (r, m) in diff.items():
            print(f"DIFF {k}: recorded={r} generated={m}")
        print(f"{a.run}: {'MATCH' if not diff else f'{len(diff)} differences'} ({len(mine)} overrides)")
        sys.exit(1 if diff else 0)
    if not a.out:
        raise SystemExit("--out or --compare is required")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(o, indent=1) + "\n")
    if a.validate:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        with initialize_config_dir(config_dir=str(Path(env("RLC_VERL_DIR")) / "verl/trainer/config"),
                                   version_base=None):
            cfg = compose(config_name="ppo_trainer", overrides=o)
        out.with_suffix(".resolved.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    print(out, len(o))


if __name__ == "__main__":
    main()
