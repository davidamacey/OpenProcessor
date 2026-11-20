"""An incremental run equals a full build on the same state (risk R4), and keeps untouched groups."""

from __future__ import annotations

import numpy as np
import pytest

from src.services.near_duplicates.build import full_build
from src.services.near_duplicates.pending import enqueue_keys
from src.services.near_duplicates.rescore import rescore

from .engine import make_env, near, seed_images, vectors_of


pytestmark = [pytest.mark.db, pytest.mark.asyncio]


async def test_incremental_equals_full(pg, project) -> None:
    groups = {
        'g1': ['i01', 'i02', 'i03', 'i04', 'i05'],
        'g2': ['i06', 'i07', 'i08'],
        'g3': ['i09', 'i10'],
        'g4': ['i11', 'i12'],  # untouched below
    }
    singles = [f's{n:02d}' for n in range(15)]
    lib = await seed_images(pg, project, groups, singles)
    env = await make_env(pg, lib)
    first = await full_build(env)
    assert first is not None
    before = lib.snapshot(first.run_id, 'dedup')
    assert set(before) == {frozenset(m) for m in groups.values()}

    # changes: two newcomers join g1, g2 loses a member, g3 splits apart, a new pair appears
    vectors = vectors_of(groups, singles, lib.dim)
    direction_g1 = np.asarray(vectors['i01'])
    lib.add_photos(
        {
            'n1': near(direction_g1, 101),
            'n2': near(direction_g1, 102),
            'p1': near(np.asarray(vectors['s05']), 103),
        }
    )
    deleted_key = lib.photos['i08']
    lib.drop_photo('i08')
    lib.set_vector('i10', vectors['s00'])  # now identical to a single
    async with env.scope() as session:
        await enqueue_keys(session, project, 'image', [lib.photos['n1'], lib.photos['n2']], 'added')
        await enqueue_keys(session, project, 'image', [deleted_key], 'deleted')
        await enqueue_keys(
            session, project, 'image', [lib.photos['i10'], lib.photos['p1']], 'vector_changed'
        )

    outcome = await rescore(env)
    assert outcome.summary is not None
    assert outcome.claimed == 5
    incremental = {p: lib.snapshot(outcome.summary.run_id, p) for p in ('dedup', 'leak')}

    full = await full_build(env)
    assert full is not None
    rebuilt = {p: lib.snapshot(full.run_id, p) for p in ('dedup', 'leak')}
    for purpose in ('dedup', 'leak'):
        assert {m: rep for m, (rep, _) in incremental[purpose].items()} == {
            m: rep for m, (rep, _) in rebuilt[purpose].items()
        }
    # the untouched group g4 kept its lineage id
    assert incremental['dedup'][frozenset(groups['g4'])][1] == before[frozenset(groups['g4'])][1]
    assert rebuilt['dedup'][frozenset(groups['g4'])][1] == before[frozenset(groups['g4'])][1]


async def test_a_group_that_gains_members_keeps_its_lineage(pg, project) -> None:
    lib = await seed_images(pg, project, {'g': ['a1', 'a2', 'a3']}, ['s1', 's2'])
    env = await make_env(pg, lib)
    first = await full_build(env)
    assert first is not None
    lineage = next(iter(lib.snapshot(first.run_id, 'dedup').values()))[1]
    vectors = vectors_of({'g': ['a1', 'a2', 'a3']}, ['s1', 's2'], lib.dim)
    lib.add_photos({'a4': near(np.asarray(vectors['a1']), 9)})
    async with env.scope() as session:
        await enqueue_keys(session, project, 'image', [lib.photos['a4']], 'added')
    outcome = await rescore(env)
    assert outcome.summary is not None
    ((members, (_, carried)),) = lib.snapshot(outcome.summary.run_id, 'dedup').items()
    assert members == {'a1', 'a2', 'a3', 'a4'}
    assert carried == lineage
