"""Qwen3 (Hermes-style) tool calls: parse a generated assistant turn, and render a call the way the template does.

Port of src/AdvancedNLP/agentdojo_rl/tool_calls.py @ d00d9e2 (Qwen3.5 XML format) to the Qwen3 chat template
(Qwen/Qwen3-1.7B @ 70d244cc). The Qwen3 template lists the tools in the system turn and renders a past call as

    <tool_call>
    {"name": NAME, "arguments": ARGS_JSON}
    </tool_call>

(``arguments | tojson`` for a dict, the raw string if arguments is already a string); several calls are separated
by a newline. Tool results are rendered as ``<tool_response>\\nRESULT\\n</tool_response>`` blocks inside a user turn.

Parsing inverts that: every ``<tool_call>...</tool_call>`` block is JSON-decoded; a block that is not a JSON object
with a string "name" (and, if present, an object "arguments" or a JSON string encoding one) is malformed and is not
executed. Semantics kept from the XML parser: ``content`` is the text before the first ``<tool_call>`` with think
blocks and special tokens removed; ``malformed`` is set when a ``<tool_call>`` was opened and no call could be parsed
or a block was never closed (``n_malformed_blocks`` also counts bad blocks next to good ones). An episode loop treats a turn with no parsed call as the final answer.
``tests/test_tool_calls.py`` checks render (real tokenizer) -> parse identity.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
SPECIAL_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")
EOS_STRINGS = ("<|im_end|>", "<|endoftext|>")


@dataclass
class ParsedCall:
    name: str
    args: dict[str, Any]
    raw: str


@dataclass
class ParsedTurn:
    content: str  # assistant text before the first tool call, think blocks and special tokens removed
    calls: list[ParsedCall] = field(default_factory=list)
    # A "<tool_call>" was opened but a block could not be parsed into a call (truncated, bad JSON, wrong shape).
    malformed: bool = False
    n_malformed_blocks: int = 0


def strip_text(text: str) -> str:
    text = THINK_RE.sub("", text)
    if "</think>" in text:  # thinking opened in the prompt, closed in the response
        text = text.split("</think>")[-1]
    for tok in SPECIAL_TOKENS:
        text = text.replace(tok, "")
    return text.strip()


def strip_eos(text: str) -> str:
    """Remove trailing end-of-turn special tokens only (the visible text of a generated turn)."""
    changed = True
    while changed:
        changed = False
        for tok in EOS_STRINGS:
            if text.endswith(tok):
                text = text[: -len(tok)]
                changed = True
    return text


def _parse_block(block: str) -> ParsedCall | None:
    try:
        obj = json.loads(block.strip())
    except Exception:  # noqa: BLE001 - malformed JSON is a model error, not an exception
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"].strip():
        return None
    args = obj.get("arguments", {})
    if isinstance(args, str):  # the template prints string arguments verbatim; accept a JSON-encoded object
        try:
            args = json.loads(args) if args.strip() else {}
        except Exception:  # noqa: BLE001
            return None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None
    return ParsedCall(name=obj["name"].strip(), args=args, raw=block)


def parse_assistant_turn(text: str, tool_schemas: dict[str, dict[str, Any]] | None = None) -> ParsedTurn:
    """Parse one generated assistant turn. ``tool_schemas`` is accepted for interface parity with the XML parser
    (JSON arguments carry their own types, so no schema-driven conversion is needed)."""
    del tool_schemas
    calls: list[ParsedCall] = []
    blocks = TOOL_CALL_RE.findall(text)
    bad = 0
    for block in blocks:
        call = _parse_block(block)
        if call is None:
            bad += 1
        else:
            calls.append(call)
    first = text.find("<tool_call>")
    unclosed = text.count("<tool_call>") - len(blocks)
    bad += max(unclosed, 0)
    content = strip_text(text[:first] if first >= 0 else text)
    # same rule as the XML parser: malformed iff a <tool_call> was opened and no call parsed or a tag is unclosed;
    # n_malformed_blocks additionally counts unparsable blocks next to good ones
    malformed = first >= 0 and (not calls or unclosed > 0)
    return ParsedTurn(content=content, calls=calls, malformed=malformed, n_malformed_blocks=bad)


def render_tool_call(name: str, args: dict[str, Any] | str) -> str:
    """One call exactly as the Qwen3 chat template renders it (``tojson`` = json.dumps(ensure_ascii=False))."""
    arg_text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return '<tool_call>\n{"name": "' + name + '", "arguments": ' + arg_text + "}\n</tool_call>"


def render_tool_responses(results: list[str]) -> str:
    """Content of the user turn the template builds from consecutive tool messages (between 'user\\n' and <|im_end|>)."""
    return "\n".join(f"<tool_response>\n{r}\n</tool_response>" for r in results)
