"""A human verdict binds every later run: 'different' splits, 'same' joins."""

from __future__ import annotations

import uuid

import pytest

from src.db.repos import claims
from src.domain import claim_builders
from src.services.near_duplicates.build import full_build, group_stored

from .engine import IMAGES, image_docs, make_env, snapshot


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


def _w(name: str) -> str:
    """A member's wire id: a verdict names its pair by wire id."""
    return name.encode().hex().ljust(32, '0')


async def _decide(env, a: str, b: str, decision: str) -> None:
    lo, hi = sorted((_w(a), _w(b)))
    drafts = claim_builders.duplicate_verdict(
        lo, hi, verdict_id=uuid.uuid4(), level='image', decision=decision
    )
    async with env.scope() as session:
        await claims.append_claims(session, env.project_id, drafts)


async def test_different_splits_and_same_joins_in_a_full_build_and_a_regroup(pg, project) -> None:
    w = {n: _w(n) for n in ('a1', 'a2', 'b1', 'b2', 's1', 's2')}
    docs = {
        IMAGES: image_docs({'g': [w['a1'], w['a2']], 'h': [w['b1'], w['b2']]}, [w['s1'], w['s2']])
    }
    env, _ = await make_env(pg, project, docs)
    await _decide(env, 'a1', 'a2', 'different')
    await _decide(env, 's1', 's2', 'same')

    expected = {frozenset({w['b1'], w['b2']}), frozenset({w['s1'], w['s2']})}
    built = await full_build(env)
    assert built is not None
    assert {frozenset(m) for m in snapshot(pg, built.run_id, 'dedup')} == expected
    regrouped = await group_stored(env, scored=0)
    assert {frozenset(m) for m in snapshot(pg, regrouped.run_id, 'dedup')} == expected
