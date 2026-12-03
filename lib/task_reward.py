"""Deterministic training verifiers for DAPO scalars and restricted science MCQs.

Reuse the project's final-answer/boxed extraction helpers. Integer labels accept
signed digits with optional zero-only decimal suffix; leading zeros are allowed.
Percent signs, units and expressions are rejected, never stripped. No LLM judging,
symbolic solver, external API or hidden timeout-to-zero conversion occurs here.
Math final-test symbolic equivalence is a separate evaluation protocol.
"""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))  # lib/ (agent_post_training)
from agent_post_training.rewards.math_reward import final_answer_region, last_boxed_only_string, remove_boxed


def compute_score(data_source,solution_str,ground_truth,extra_info=None,require_think_close=False,**kwargs):
    if data_source not in {'rlcourse_dapo_math','rlcourse_science'}:
        raise ValueError('Unsupported verifiable task: '+str(data_source))
    if not isinstance(ground_truth,str):raise TypeError('Ground truth must be a string')
    gold=ground_truth.strip()
    if data_source=='rlcourse_dapo_math' and not re.fullmatch(r'-?\d+',gold):
        raise ValueError('DAPO scalar verifier requires an integer source label')
    if data_source=='rlcourse_science' and not re.fullmatch('[A-D]',gold):
        raise ValueError('Science verifier requires one A-D letter')
    region=final_answer_region(solution_str,require_think_close)
    # Restrict the reused parser to the last marker: its spaced-box branch
    # otherwise prefers an earlier \boxed value over a later braced answer.
    start=max(region.rfind('\\boxed'),region.rfind('\\fbox')) if region is not None else -1
    boxed=last_boxed_only_string(region[start:]) if start>=0 else None
    correct=False
    if boxed:
        if data_source=='rlcourse_dapo_math':
            try:answer=remove_boxed(boxed).strip()
            except AssertionError:answer=''
            if len(answer)<=128 and re.fullmatch(r'[+-]?[0-9]+(?:\.0+)?',answer):
                correct=int(answer.split('.')[0])==int(gold)
        else:
            try:correct=remove_boxed(boxed).strip()==gold
            except AssertionError:correct=False
    return dict(score=float(correct),acc=float(correct),answer_found=float(boxed is not None),think_closed=float(region is not None))
