"""Vendored official IFEval checker code (google-research instruction_following_eval).

Source: https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval
Files: instructions.py, instructions_registry.py, instructions_util.py, evaluation_lib.py.
Upstream sha256 (before the import-line rewrite):
  instructions.py          60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf
  instructions_registry.py ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc
  instructions_util.py     a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b
  evaluation_lib.py        35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c
Only modification: absolute imports renamed to this package. Do not edit the checkers.
"""
