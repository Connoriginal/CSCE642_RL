"""Puts rlcourse/ (package ``safety``) and the pinned verl checkout on sys.path; CPU only, offline."""

import os
import sys
from pathlib import Path

import pytest

MIXED = Path(__file__).resolve().parents[2]
VERL = os.environ.get("VERL_DIR", os.environ.get("RLC_VERL_DIR", "<unset $RLC_VERL_DIR>"))
for p in (str(MIXED), VERL):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

QWEN3 = os.environ.get("QWEN3_PATH", os.path.join(os.environ.get("HF_HOME", "<unset $HF_HOME>"), "hub/models--Qwen--Qwen3-1.7B/snapshots/"
                                                 "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"))


@pytest.fixture(scope="session")
def qwen3_path() -> str:
    if not (Path(QWEN3) / "tokenizer_config.json").exists():
        pytest.skip(f"Qwen3-1.7B snapshot not found at {QWEN3}")
    return QWEN3


@pytest.fixture(scope="session")
def tok(qwen3_path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(qwen3_path)


@pytest.fixture(scope="session")
def builder(tok):
    from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

    return create_continuous_token_builder(tok, hf_model_type="qwen3", chat_template_kwargs={"enable_thinking": False})
