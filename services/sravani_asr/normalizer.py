"""Loads shared Indian legal ASR normalizer directly without triggering auth/jwt package init."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_NORM_PATH = Path(__file__).resolve().parents[2] / "shared" / "nyayasetu_shared" / "legal_asr_norm.py"
_spec = importlib.util.spec_from_file_location("nyayasetu_legal_asr_norm", str(_NORM_PATH))
assert _spec and _spec.loader
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

CANONICAL_TERMS = _mod.CANONICAL_TERMS
CRITICAL_LEGAL_ENTITIES = _mod.CRITICAL_LEGAL_ENTITIES
normalize_asr_text = _mod.normalize_asr_text
restore_legal_citations = _mod.restore_legal_citations
