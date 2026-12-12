"""``op.periodic.open_vocab_sweep``: start the project's ``open_vocab_drain`` only when there is an active
set, the project's choice runs the stage ``open_vocab`` and an image is left ``pending``. The exclusive group of the job kind
coalesces repeat starts, so a second tick while one drain runs adds nothing.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from fixtures.job_rows import make_project, sql

from src.services.periodic import open_vocab_sweep
from src.services.periodic.runner import run_periodic


pytestmark = [
    pytest.mark.db,
    pytest.mark.usefixtures('pg_env', 'job_env', 'producer', 'wakes'),
]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    state = {'active': (SimpleSet(), 2)}

    async def active() -> Any:
        return state['active']

    monkeypatch.setattr(open_vocab_sweep, 'current_active_set', active)
    return state


class SimpleSet:
    """The sweep reads only whether a set is active."""


ALL_STAGES = ('detect', 'pose', 'open_vocab', 'region', 'embed_crops', 'embed_frame', 'faces', 'ocr',
              'near_duplicates', 'signals', 'clustering', 'previews')  # fmt: skip


def choose(pg, pid: uuid.UUID, *, open_vocab: bool) -> None:
    """The project's stored processing choice, with ``open_vocab`` as asked and every stage a workspace holds
    otherwise off."""
    import json

    stages = {s: s == 'open_vocab' and open_vocab for s in ALL_STAGES if s != 'faces'}
    sql(
        pg,
        'INSERT INTO project_settings (project_id, updated_by, processing) VALUES (%s, %s, %s)',
        pid,
        'test',
        json.dumps({'preset': 'custom', 'stages': stages}),
    )


def leave_pending(pg, pid: uuid.UUID, state: str = 'pending') -> None:
    """A photo of the project with an ``open_vocab`` ledger entry in ``state``, as the ingest-time
    opt-in writes it."""
    image_id = uuid.uuid4()
    [(photo_key,)] = sql(
        pg,
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', 'test') "
        'RETURNING photo_key',
        pid,
        image_id,
        image_id.bytes,
        f'source/{image_id.hex}.jpg',
    )
    sql(
        pg,
        'INSERT INTO analysers (kind, name, version, config_sha256) '
        "VALUES ('open_vocab', 'street', '2', %s) ON CONFLICT DO NOTHING",
        'a' * 64,
    )
    [(analyser,)] = sql(
        pg,
        "SELECT analyser_id FROM analysers WHERE kind = 'open_vocab' AND name = 'street' "
        "AND version = '2' AND config_sha256 = %s",
        'a' * 64,
    )
    sql(
        pg,
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "VALUES (%s, %s, 'open_vocab', %s, %s)",
        photo_key,
        pid,
        analyser,
        state,
    )


def drains(pg, pid) -> int:
    rows = sql(pg, "SELECT 1 FROM jobs WHERE kind = 'open_vocab_drain' AND project_id = %s", pid)
    return len(rows)


def tick() -> Any:
    return run_periodic('open_vocab_sweep', open_vocab_sweep.tick())


def test_pending_images_of_a_project_that_runs_the_stage_start_one_drain(pg, world) -> None:
    pid = make_project(pg)
    choose(pg, pid, open_vocab=True)
    leave_pending(pg, pid)
    tick()
    tick()  # the unique index of the exclusive group coalesces the second start
    assert drains(pg, pid) == 1


def test_nothing_pending_starts_nothing(pg, world) -> None:
    pid = make_project(pg)
    choose(pg, pid, open_vocab=True)
    leave_pending(pg, pid, state='done')
    tick()
    assert drains(pg, pid) == 0


def test_a_pending_photo_of_another_project_starts_nothing(pg, world) -> None:
    mine = make_project(pg)
    choose(pg, mine, open_vocab=True)
    leave_pending(pg, make_project(pg))
    tick()
    assert drains(pg, mine) == 0


def test_a_project_whose_choice_has_the_stage_off_starts_nothing(pg, world) -> None:
    pid = make_project(pg)
    choose(pg, pid, open_vocab=False)
    leave_pending(pg, pid)
    tick()
    assert drains(pg, pid) == 0


def test_no_active_set_starts_nothing(pg, world) -> None:
    pid = make_project(pg)
    choose(pg, pid, open_vocab=True)
    leave_pending(pg, pid)
    world['active'] = None
    tick()
    assert drains(pg, pid) == 0
