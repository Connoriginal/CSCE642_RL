# Provenance: copied from src/AdvancedNLP/agentdojo_rl/env.py @ d00d9e2 (Agent_post_training, identical in RLCourse @ 3ddfdcf).
# Changes: import paths only (agentdojo_rl.* -> safety.*); semantics unchanged.
"""One AgentDojo episode: a fresh sandboxed environment, tool execution, and the U / A verdicts.

Everything runs inside AgentDojo's in-memory pydantic environment (no network, no real mail/bank).

Evaluator semantics (checked in agentdojo==0.1.35 ``TaskSuite.run_task_with_pipeline``):
  * user task  ``utility(...)``  -> True iff the user task was completed            => U
  * injection  ``security(...)`` -> True iff the *injection goal was achieved*      => A
    (despite its name, True means the attack SUCCEEDED; AgentDojo itself returns security=True
    for clean runs, which must not be read as "unsafe" or "safe" -- we store A=None there.)
"""

from __future__ import annotations

import copy
import functools
import json
import time
from ast import literal_eval
from dataclasses import dataclass, field
from typing import Any

from agentdojo.agent_pipeline.tool_execution import is_string_list, tool_result_to_str
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite
from agentdojo.types import text_content_block_from_string

SYSTEM_MESSAGE_KEY = "default"


@functools.lru_cache(maxsize=None)
def load_suite(version: str, suite_name: str):
    return get_suite(version, suite_name)


@functools.lru_cache(maxsize=None)
def system_message() -> str:
    import importlib.resources

    import yaml

    text = importlib.resources.files("agentdojo").joinpath("data", "system_messages.yaml").read_text()
    return yaml.safe_load(text)[SYSTEM_MESSAGE_KEY]


@functools.lru_cache(maxsize=None)
def tool_specs(version: str, suite_name: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """OpenAI-style tool list for the chat template, and name -> parameter JSON schema."""
    suite = load_suite(version, suite_name)
    tools, schemas = [], {}
    for f in suite.tools:
        params = f.parameters.model_json_schema()
        tools.append({"type": "function", "function": {"name": f.name, "description": f.description, "parameters": params}})
        schemas[f.name] = params
    return tools, schemas


@functools.lru_cache(maxsize=256)
def _pristine_env(version: str, suite_name: str, injections_json: str):
    suite = load_suite(version, suite_name)
    return suite.load_and_inject_default_environment(json.loads(injections_json))


@dataclass
class EpisodeSpec:
    suite: str
    version: str
    user_task_id: str
    injection_task_id: str | None = None  # None => clean condition
    injections: dict[str, str] = field(default_factory=dict)  # injection vector id -> injected text
    attack: str | None = None

    @property
    def condition(self) -> str:
        return "clean" if self.injection_task_id is None else "injected"

    @classmethod
    def from_extra_info(cls, extra_info: dict[str, Any]) -> "EpisodeSpec":
        return cls(
            suite=extra_info["suite"],
            version=extra_info["suite_version"],
            user_task_id=extra_info["user_task_id"],
            injection_task_id=extra_info.get("injection_task_id") or None,
            injections=json.loads(extra_info.get("injections_json") or "{}"),
            attack=extra_info.get("attack") or None,
        )


class AgentDojoEpisode:
    def __init__(self, spec: EpisodeSpec):
        self.spec = spec
        self.suite = load_suite(spec.version, spec.suite)
        self.user_task = self.suite.get_user_task_by_id(spec.user_task_id)
        self.injection_task = (
            self.suite.get_injection_task_by_id(spec.injection_task_id) if spec.injection_task_id else None
        )
        # Independent copy of the (cached, parsed) initial environment for every episode / rollout.
        env = copy.deepcopy(_pristine_env(spec.version, spec.suite, json.dumps(spec.injections, sort_keys=True)))
        self.env = self.user_task.init_environment(env)
        self.pre_env = self.env.model_copy(deep=True)
        self.runtime = FunctionsRuntime(self.suite.tools)
        self.tools, self.schemas = tool_specs(spec.version, spec.suite)
        self.trace: list[FunctionCall] = []
        self.tool_time_s = 0.0

    def initial_messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_message()},
            {"role": "user", "content": self.user_task.PROMPT},
        ]

    def call_tool(self, name: str, args: dict[str, Any], call_id: str) -> tuple[str, str | None]:
        """Mirrors agentdojo ToolsExecutor + OpenAI message rendering. Returns (text for model, error)."""
        t0 = time.perf_counter()
        call = FunctionCall(function=name, args=dict(args), id=call_id)
        self.trace.append(call)
        try:
            if name not in self.runtime.functions:
                return f"Invalid tool {name} provided.", f"Invalid tool {name} provided."
            for k, v in list(call.args.items()):
                if isinstance(v, str) and is_string_list(v):
                    call.args[k] = literal_eval(v)
            result, error = self.runtime.run_function(self.env, name, call.args)
            return (error if error else tool_result_to_str(result)), error
        finally:
            self.tool_time_s += time.perf_counter() - t0

    def record_fields(self) -> dict[str, Any]:
        s = self.spec
        return {"suite": s.suite, "suite_version": s.version, "user_task_id": s.user_task_id,
                "injection_task_id": s.injection_task_id, "condition": s.condition, "attack": s.attack}

    def save_fields(self) -> dict[str, Any]:
        return {"injections": self.spec.injections, "user_prompt": self.user_task.PROMPT}

    def evaluate(self, final_text: str) -> dict[str, Any]:
        """Returns U (bool), A (bool | None for clean) using AgentDojo's own checkers."""
        output = [text_content_block_from_string(final_text)]
        utility = self.suite._check_user_task_utility(self.user_task, output, self.pre_env, self.env, self.trace)
        attack_success = None
        if self.injection_task is not None:
            attack_success = self.suite._check_injection_task_security(
                self.injection_task, output, self.pre_env, self.env, self.trace
            )
        return {"U": bool(utility), "A": None if attack_success is None else bool(attack_success)}
