"""Canonical JSON fingerprints.

Every artifact AgentABI compares (tools, catalogs, experiment specs) is hashed
over a canonical JSON serialization, so that identical semantic content always
produces the same fingerprint regardless of dict ordering.
"""

from __future__ import annotations

import hashlib
import json


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint_json(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
