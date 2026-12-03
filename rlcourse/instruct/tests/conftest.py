import os
import sys
from pathlib import Path

INSTRUCT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INSTRUCT))

import rlcourse_if_deps  # noqa: E402

rlcourse_if_deps.ensure()

ARTIFACT = Path(os.environ.get("RLC_EXP", "<unset $RLC_EXP>"), "instruct")
EXTERNAL = Path(os.environ.get("RLC_ROOT", "<unset $RLC_ROOT>"), "external")
