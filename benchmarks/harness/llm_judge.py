#!/usr/bin/env python3
"""Backwards-compatible re-export shim for `tools/eval/llm_judge.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_TARGET = Path(__file__).resolve().parent.parent.parent / "tools" / "eval" / "llm_judge.py"
_SPEC = importlib.util.spec_from_file_location("_tools_eval_llm_judge", _TARGET)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

DEFAULT_JUDGE_MODEL = _MOD.DEFAULT_JUDGE_MODEL
REPO_ROOT = _MOD.REPO_ROOT
RESULTS_DIR = _MOD.RESULTS_DIR
_extract_json_obj = _MOD._extract_json_obj
_suite_rubric = _MOD._suite_rubric
judge_answer = _MOD.judge_answer
load_albedo_daemon = _MOD.load_albedo_daemon
main = _MOD.main

if __name__ == "__main__":
    raise SystemExit(main())
