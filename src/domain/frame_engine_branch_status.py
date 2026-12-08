"""The ``branch_status`` output of the frame engine: one JSON string with the state of each
requested branch (:mod:`src.domain.frame_engine_wire` documents the vocabulary). Pure JSON,
standard library only.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal, cast


if TYPE_CHECKING:
    from collections.abc import Mapping

BranchState = Literal['ok', 'error', 'not_run']


def encode_branch_status(states: Mapping[str, tuple[BranchState, str]]) -> str:
    """``{name: {"status": ..., "reason": ...}}``; ``reason`` only for ``error``."""
    out: dict[str, dict[str, str]] = {}
    for name, (state, reason) in states.items():
        out[name] = {'status': state, 'reason': reason} if state == 'error' else {'status': state}
    return json.dumps(out, sort_keys=True)


def decode_branch_status(text: str | bytes) -> dict[str, tuple[BranchState, str]]:
    """The inverse of :func:`encode_branch_status`; raises ``ValueError`` on anything else."""
    body = json.loads(text)
    if not isinstance(body, dict):
        raise ValueError('branch_status is not an object')
    out: dict[str, tuple[BranchState, str]] = {}
    for name, entry in body.items():
        state = entry.get('status') if isinstance(entry, dict) else None
        if state not in ('ok', 'error', 'not_run'):
            raise ValueError(f'branch_status {name!r}: bad status {state!r}')
        out[name] = (cast('BranchState', state), str(entry.get('reason', '')))
    return out
