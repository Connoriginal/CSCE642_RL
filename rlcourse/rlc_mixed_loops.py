"""Registers the RLCourse mixed-task agent loops in every process that imports verl.

Loaded through VERL_USE_EXTERNAL_MODULES=rlc_mixed_loops (set by the launcher). Single-turn tasks use verl's
built-in "single_turn_agent". Optional loops are imported only when their module exists, and a missing one is
reported loudly by the data check in the launcher (rows name their agent_name explicitly).
"""
import importlib.util

import puzzle_loop_v2  # noqa: F401  registers "rlcourse_puzzle_v2"

if importlib.util.find_spec("safety.loop") is not None:
    import safety.loop  # noqa: F401  registers "rlcourse_agentdog"
