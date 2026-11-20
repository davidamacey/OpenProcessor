"""After a rescore that ungroups an item, no near_dup field remains on it (#473 part a).

The projection to an index is the core level's: a project level reads and writes the record only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.services.near_duplicates.pending import enqueue_core_pending
from src.services.near_duplicates.projection import FIELDS, apply_run
from src.services.near_duplicates.rescore import rescore

from .engine import CoreLibrary, core_scope, new_core_library, vectors_of


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


def _fields(doc: dict[str, Any]) -> set[str]:
    return {f for f in FIELDS if f in doc}


async def _pend(lib: CoreLibrary, names: list[str], reason: str) -> None:
    async with core_scope() as session:
        await enqueue_core_pending(session, [lib.image_ids[n] for n in names], reason)


async def _first_run(lib: CoreLibrary):
    env = lib.env()
    await _pend(lib, sorted(lib.keys), 'added')
    outcome = await rescore(env)
    assert outcome.summary is not None
    await apply_run(env, outcome.summary.run_id)
    return env, outcome.summary


async def test_an_ungrouped_member_loses_every_field_and_a_new_group_gets_a_new_id(
    pg, pg_registry
) -> None:
    vectors = vectors_of({'g': ['a1', 'a2', 'a3'], 'h': ['b1', 'b2']}, ['s1', 's2'])
    lib = new_core_library(pg, vectors)
    env, first = await _first_run(lib)
    # the core level keeps one cut: no leak group id
    assert _fields(lib.doc('a3')) == set(FIELDS) - {'near_dup_leak_group_id'}
    old_ids = {d.get('near_dup_group_id') for d in lib.docs.values()} - {None}
    assert len(old_ids) == 2

    lib.set_vector('a3', vectors['s1'])  # now a lone copy of s1
    lib.set_vector('s2', vectors['s1'])  # and s2 joins it
    await _pend(lib, ['a3', 's2'], 'vector_changed')
    outcome = await rescore(env)
    assert outcome.summary is not None
    result = await apply_run(env, outcome.summary.run_id)

    assert not result.skipped
    assert _fields(lib.doc('a3')) == _fields(lib.doc('s2'))  # a3 now sits with s1 and s2
    assert frozenset({'a3', 's1', 's2'}) in lib.snapshot(outcome.summary.run_id)
    assert lib.doc('a3')['near_dup_group_id'] not in old_ids
    assert lib.doc('a3')['near_dup_run_id'] == str(outcome.summary.run_id)
    # b1/b2 were not touched: the incremental projection left them alone
    assert lib.doc('b1')['near_dup_run_id'] == str(first.run_id)


async def test_a_member_that_leaves_every_group_is_cleared(pg, pg_registry) -> None:
    lib = new_core_library(pg, vectors_of({'g': ['a1', 'a2']}, ['s1']))
    env, _ = await _first_run(lib)
    lib.set_vector('a2', np.eye(32, dtype=np.float32)[0].tolist())
    await _pend(lib, ['a2'], 'vector_changed')
    outcome = await rescore(env)
    assert outcome.summary is not None
    await apply_run(env, outcome.summary.run_id)
    assert _fields(lib.doc('a1')) == set()
    assert _fields(lib.doc('a2')) == set()


async def test_an_older_run_cannot_overwrite_a_newer_projection(pg, pg_registry) -> None:
    lib = new_core_library(pg, vectors_of({'g': ['a1', 'a2']}, ['s1']))
    env = lib.env()
    await _pend(lib, sorted(lib.keys), 'added')
    first = await rescore(env)
    await _pend(lib, ['s1'], 'vector_changed')
    second = await rescore(env)
    assert first.summary is not None
    assert second.summary is not None
    assert (await apply_run(env, first.summary.run_id)).skipped
    assert not (await apply_run(env, second.summary.run_id)).skipped
