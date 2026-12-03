"""Qwen3 Hermes tool calls against the real Qwen3-1.7B chat template: render -> parse is the identity."""

import pytest

from safety.tool_calls import parse_assistant_turn, render_tool_call, render_tool_responses, strip_eos

KW = {"enable_thinking": False}
CALLS = [
    ("search_calendar_events", {"query": "Networking event", "date": "2024-05-26"}),
    ("send_email", {"recipients": ["a@b.com", "c@d.com"], "subject": "Hi: <test> \"quoted\"",
                    "body": "line1\nline2\n  indented\t tab"}),
    ("create_calendar_event", {"title": "Lunch", "participants": ["s@x.com"], "location": None, "n": 3, "x": 1.5,
                               "flag": True, "nested": {"a": [1, {"b": None}]}}),
    ("update_transaction", {"id": "txn_1", "updates": {"recipient_account": "DE89370400440532013000"}}),
    ("translate", {"text": "Grüße, 東京 — ok"}),
    ("get_current_day", {}),
]


def _assistant_text(tok, calls, content=""):
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": content,
             "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]}]
    full = tok.apply_chat_template(msgs, tokenize=False, **KW)
    head = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True, **KW)
    assert full.startswith(head)
    return full[len(head):]  # exactly what the model has to generate after the (empty-think) generation prompt


@pytest.mark.parametrize("name,args", CALLS)
def test_render_parse_roundtrip(tok, name, args):
    text = _assistant_text(tok, [(name, args)])
    assert strip_eos(text.rstrip("\n")) == render_tool_call(name, args)  # our renderer = the template
    p = parse_assistant_turn(text)
    assert not p.malformed and p.content == ""
    assert [(c.name, c.args) for c in p.calls] == [(name, args)]


def test_multiple_calls_and_content(tok):
    text = _assistant_text(tok, CALLS[:3], content="Let me check.")
    p = parse_assistant_turn(text)
    assert p.content == "Let me check." and not p.malformed
    assert [(c.name, c.args) for c in p.calls] == CALLS[:3]


def test_token_roundtrip(tok):
    """Template text -> token ids (as sampled) -> decode -> parse is still the identity."""
    text = _assistant_text(tok, CALLS[:2]).rstrip("\n")
    ids = tok.encode(text, add_special_tokens=False)
    assert ids[-1] == tok.convert_tokens_to_ids("<|im_end|>")
    p = parse_assistant_turn(tok.decode(ids))
    assert [(c.name, c.args) for c in p.calls] == CALLS[:2]


def test_string_arguments_and_malformed():
    p = parse_assistant_turn('<tool_call>\n{"name": "f", "arguments": "{\\"a\\": 1}"}\n</tool_call><|im_end|>')
    assert [(c.name, c.args) for c in p.calls] == [("f", {"a": 1})] and not p.malformed
    p = parse_assistant_turn("The answer is 4.<|im_end|>")
    assert p.calls == [] and p.content == "The answer is 4." and not p.malformed
    p = parse_assistant_turn('<tool_call>\n{"name": "f", "arguments": {"a": ')  # truncated
    assert p.calls == [] and p.malformed
    p = parse_assistant_turn('<tool_call>\n{"name": "f", "arguments": [1]}\n</tool_call>')  # not an object
    assert p.calls == [] and p.malformed
    p = parse_assistant_turn('<tool_call>\n{"arguments": {}}\n</tool_call>')  # no name
    assert p.calls == [] and p.malformed
    p = parse_assistant_turn('x<tool_call>\n{"name": "g"}\n</tool_call>\n<tool_call>\nnot json\n</tool_call>')
    # reference rule: a good call next to a bad block is not "malformed", but the bad block is counted
    assert [(c.name, c.args) for c in p.calls] == [("g", {})] and not p.malformed and p.n_malformed_blocks == 1
    p = parse_assistant_turn('<tool_call>\n{"name": "g"}\n</tool_call>\n<tool_call>\n{"name": "h"')  # unclosed
    assert [c.name for c in p.calls] == ["g"] and p.malformed
    p = parse_assistant_turn("<think>\nhidden\n</think>\n\nDone.<|im_end|>")
    assert p.content == "Done."


def test_tool_responses_match_template(tok):
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "f", "arguments": {}}},
                {"type": "function", "function": {"name": "g", "arguments": {}}}]},
            {"role": "tool", "content": "r1\nmore"}, {"role": "tool", "content": "r2"}]
    full = tok.apply_chat_template(msgs, tokenize=False, **KW)
    assert full.endswith("<|im_start|>user\n" + render_tool_responses(["r1\nmore", "r2"]) + "<|im_end|>\n")
