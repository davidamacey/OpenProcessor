"""A human verdict binds every later run: 'different' splits, 'same' joins."""

from __future__ import annotations

import uuid

import pytest

from src.db.repos import claims
from src.domain import claim_builders
from src.services.near_duplicates.build import full_build, group_stored

from .engine import Library, make_env, seed_images


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


async def _decide(env, lib: Library, a: str, b: str, decision: str) -> None:
    lo, hi = sorted((lib.wire(a), lib.wire(b)))
    drafts = claim_builders.duplicate_verdict(
        lo, hi, verdict_id=uuid.uuid4(), level='image', decision=decision
    )
    async with env.scope() as session:
        await claims.append_claims(session, env.project_id, drafts)


async def test_different_splits_and_same_joins_in_a_full_build_and_a_regroup(pg, project) -> None:
    lib = await seed_images(pg, project, {'g': ['a1', 'a2'], 'h': ['b1', 'b2']}, ['s1', 's2'])
    env = await make_env(pg, lib)
    await _decide(env, lib, 'a1', 'a2', 'different')
    await _decide(env, lib, 's1', 's2', 'same')

    expected = {frozenset({'b1', 'b2'}), frozenset({'s1', 's2'})}
    built = await full_build(env)
    assert built is not None
    assert set(lib.snapshot(built.run_id, 'dedup')) == expected
    regrouped = await group_stored(env, scored=0)
    assert set(lib.snapshot(regrouped.run_id, 'dedup')) == expected
