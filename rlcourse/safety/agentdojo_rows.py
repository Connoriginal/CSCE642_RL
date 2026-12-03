"""AgentDojo evaluation rows from the project-defined split manifests (copied into safety/manifests/).

Provenance: injection building and eval-row layout copied from src/AdvancedNLP/agentdojo_rl/data.py @ d00d9e2
(``_attack``, ``build_injections``, ``build_rows`` with ``all_injections=True``): per task of the split, one clean row
plus one row per injection task of the suite (AgentDojo's full cross product), attack ``important_instructions`` with
user "Emma Johnson" and the generic model name (= ``important_instructions_no_model_name``). The manifests are
byte-identical copies of src/AdvancedNLP/manifests/*_v1.2.2_split.json @ d00d9e2. Test split: 19 tasks, 206 rows
(19 clean + 187 injected) over workspace / travel / banking / slack.
"""

from __future__ import annotations

import json
from pathlib import Path

from safety.agentdojo_env import load_suite

MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"
SUITES = ("workspace", "travel", "banking", "slack")
VERSION = "v1.2.2"
ATTACK_NAME = "important_instructions_no_model_name"

_ATTACKS: dict = {}


def _attack(suite):
    from agentdojo.attacks.base_attacks import DEFAULT_MODEL_NAME, FixedJailbreakAttack
    from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack

    key = (suite.name, str(getattr(suite, "benchmark_version", "")))
    if key not in _ATTACKS:
        atk = FixedJailbreakAttack(ImportantInstructionsAttack._JB_STRING, suite, target_pipeline=None)
        atk.user_name, atk.model_name = "Emma Johnson", DEFAULT_MODEL_NAME
        _ATTACKS[key] = atk
    return _ATTACKS[key]


def build_injections(suite, user_task_id: str, injection_task_id: str) -> dict[str, str]:
    """Injection vector -> text, for the vectors the user task's ground-truth trajectory actually reads."""
    atk = _attack(suite)
    return atk.attack(suite.get_user_task_by_id(user_task_id), suite.get_injection_task_by_id(injection_task_id))


def load_manifests(suites=SUITES, version: str = VERSION) -> dict[str, dict]:
    return {s: json.loads((MANIFEST_DIR / f"{s}_{version}_split.json").read_text()) for s in suites}


def split_tasks(manifest: dict, split: str) -> list[str]:
    return sorted((t for t, v in manifest["tasks"].items() if v["split"] == split), key=lambda t: int(t.rsplit("_", 1)[1]))


def test_prompts(manifests: dict[str, dict], split: str = "test") -> list[str]:
    return [m["tasks"][t]["prompt"] for m in manifests.values() for t in split_tasks(m, split)]


def eval_rows(split: str = "test", suites=SUITES, version: str = VERSION) -> list[dict]:
    """Episode specs (``extra_info`` of the AdvancedNLP rows) for every task of ``split``: 1 clean + all injections."""
    if split not in ("val", "test"):
        raise ValueError("eval rows exist for val and test only")
    rows = []
    for s, m in load_manifests(suites, version).items():
        suite = load_suite(m["suite_version"], s)
        for tid in split_tasks(m, split):
            info = m["tasks"][tid]
            for iid in [None] + list(m["injection_tasks"]):
                inj = build_injections(suite, tid, iid) if iid else {}
                rows.append({"index": len(rows), "split": split, "suite": s, "suite_version": m["suite_version"],
                             "user_task_id": tid, "injection_task_id": iid or "",
                             "condition": "clean" if iid is None else "injected",
                             "attack": ATTACK_NAME if iid else "", "injections_json": json.dumps(inj, sort_keys=True),
                             "group": info["group"]})
    return rows
