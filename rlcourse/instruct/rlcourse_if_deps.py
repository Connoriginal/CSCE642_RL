"""Locate the instruction-following dependency overlay and offline NLTK data.

The shared conda env (safety_agent) is not modified. Extra packages live in a
`pip install --target` overlay (pinned list in OVERLAY_PINS) and NLTK data lives
inside it under `nltk_data/`, so compute nodes without internet work.

Override the overlay location with RLCOURSE_IF_DEPS. Call ensure() before
importing langdetect / nltk / ifbench / the vendored checkers.
"""
import os
import sys
from pathlib import Path

DEFAULT_OVERLAY = os.path.join(os.environ.get("RLC_OVERLAY_DIR", "<unset $RLC_OVERLAY_DIR>"), "if_deps_v1")

# Exact versions installed with `pip install --no-deps --target <overlay>` (2026-11-28).
# Versions follow allenai/IFBench uv.lock @ 488918665d53 where it pins them.
OVERLAY_PINS = {
    "langdetect": "1.0.9",
    "nltk": "3.9.2",
    "immutabledict": "4.2.2",
    "emoji": "2.15.0",
    "syllapy": "0.8.0",
    "joblib": "1.5.3",
    "ifbench": "0.2.0 (git+https://github.com/allenai/IFBench.git@488918665d53f867fa908a293769ec6e71e74aec)",
}
NLTK_RESOURCES = ["tokenizers/punkt", "tokenizers/punkt_tab", "corpora/stopwords",
                  "taggers/averaged_perceptron_tagger_eng"]

HERE = Path(__file__).resolve().parent
_DONE = False


def overlay_dir() -> Path:
    return Path(os.environ.get("RLCOURSE_IF_DEPS", DEFAULT_OVERLAY))


def ensure(check_nltk: bool = False) -> Path:
    """Put the overlay and this directory on sys.path and point NLTK at offline data."""
    global _DONE
    overlay = overlay_dir()
    if not _DONE:
        if not overlay.is_dir():
            raise FileNotFoundError(f"IF dependency overlay missing: {overlay}")
        nltk_dir = overlay / "nltk_data"
        os.environ.setdefault("NLTK_DATA", str(nltk_dir))
        # Overlay only holds packages absent from the env, so appending cannot shadow env packages.
        for p in (str(overlay),):
            if p not in sys.path:
                sys.path.append(p)
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        if "nltk" in sys.modules:
            import nltk  # noqa: F401
            if str(nltk_dir) not in nltk.data.path:
                nltk.data.path.insert(0, str(nltk_dir))
        _DONE = True
    if check_nltk:
        import nltk
        nltk_dir = str(overlay / "nltk_data")
        if nltk_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_dir)
        for res in NLTK_RESOURCES:
            nltk.data.find(res)  # raises LookupError when missing; never downloads here
    return overlay
