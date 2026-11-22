"""The month counts equal a GROUP BY of ``photo_state`` after many acts, an undo and a rebuild
(pending the wave run: needs PostgreSQL 18).

A library's photos are inserted through ``insert_photos`` (half get a capture time through
``store_states(capture=...)``), then 1,000 random acts run through ``run_gallery_act`` and
``run_gallery_one`` (favourite, hide, archive, trash, untrash, a corrected time), one operation is undone,
and ``sum_timeline_now`` must equal the counts recomputed from the rows; again after
``rebuild_tallies(kinds=[11])``.
"""

from __future__ import annotations

import asyncio
import random
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from _library_gf_seed import (
    TIMELINE_NOW,
    builder_for,
    library_photos,
    library_project,
    timeline_of_rows,
)
from _storage_seed import analyser

from src.db.repos.state import store_states
from src.db.repos.sum_compact import rebuild_tallies
from src.db.session import async_session_factory, project_tx
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import CaptureCorrected, Empty, FlagSet
from src.domain.tallies import KIND_TIMELINE
from src.services.record import human


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PHOTOS = 300
ACTS = 1000
START = datetime(2018, 1, 1, tzinfo=UTC).replace(tzinfo=None)


def _act(rng: random.Random) -> tuple[str, ClaimKind, object]:
    kind = rng.choice(
        [
            ClaimKind.FAVOURITE_SET,
            ClaimKind.HIDDEN_SET,
            ClaimKind.ARCHIVED_SET,
            ClaimKind.TRASHED,
            ClaimKind.UNTRASHED,
            ClaimKind.CAPTURE_CORRECTED,
        ]
    )
    if kind in (ClaimKind.TRASHED, ClaimKind.UNTRASHED):
        return ('trash' if kind is ClaimKind.TRASHED else 'restore'), kind, Empty()
    if kind is ClaimKind.CAPTURE_CORRECTED:
        when = START + timedelta(days=rng.randrange(2000))
        return 'capture_edit', kind, CaptureCorrected(taken_local=when, location_source='user')
    return 'annotate', kind, FlagSet(value=rng.random() < 0.6)


async def _scenario(pg, project) -> None:
    keys = await library_photos(project, PHOTOS)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        parser = analyser(conn, kind='capture_parser', name='capture', version='2')
    capture = [
        {
            'photo_key': k,
            'analyser_id': parser,
            'taken_local': START + timedelta(days=7 * n),
            'exif_status': 'ok',
        }
        for n, k in enumerate(keys[::2])
    ]
    async with async_session_factory()() as session, project_tx(session, project):
        await store_states(session, project, capture=capture)
    rng = random.Random(7)
    # the newest bulk operation: the bulk cap (200 kept) has pruned the early ones, and a pruned
    # operation can no longer be undone
    last_bulk = None
    for _ in range(ACTS):
        op_kind, kind, payload = _act(rng)
        build = builder_for(kind, payload)
        if rng.random() < 0.5:
            await human.run_gallery_one(
                project,
                kind=op_kind,
                params={},
                subjects=human.GallerySubjects(photo_keys=(rng.choice(keys),)),
                build_for=build,
            )
        else:
            chosen = rng.sample(keys, rng.randrange(2, 60))
            result = await human.run_gallery_act(
                project, kind=op_kind, params={}, photo_keys=chosen, build_for=build
            )
            last_bulk = result.op_id
    assert last_bulk is not None
    await human.undo_gallery_operation(project, last_bulk)


def test_the_month_counts_equal_a_group_by_of_photo_state_after_acts_undo_and_rebuild(pg) -> None:
    project = library_project(pg, 'timeline')
    asyncio.run(_scenario(pg, project))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        expected = timeline_of_rows(conn, project)
        assert sum(r[2] for r in expected) == PHOTOS
        assert conn.execute(TIMELINE_NOW, (project,)).fetchall() == expected
    corrected = asyncio.run(
        rebuild_tallies(async_session_factory(), project, kinds=[KIND_TIMELINE])
    )
    assert corrected.get(KIND_TIMELINE, 0) == 0
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(TIMELINE_NOW, (project,)).fetchall() == expected
