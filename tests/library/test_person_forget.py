"""Forgetting a person through the people service: the dry-run counts, the confirmed count, the job it
starts and the 404 after the erasure runner has run (pending the wave run: the ``db`` marker). The
erasure itself (every table of the catalogue, the files, the audit row) is proven in
``tests/erasure/test_erasure_person.py``; here the service hands that job the right person."""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.core.exceptions import RequestRejectedError
from src.schemas.curation.library_people import ForgetRequest
from src.services.erasure import files, runner
from src.services.library.people import forget, listing


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))


@pytest.fixture
def world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The job start, replaced: its arguments are the proof, no broker is needed."""
    job = MagicMock()
    job.job.id = uuid.uuid4()
    start = AsyncMock(return_value=job)
    monkeypatch.setattr(forget, 'start_job', start)
    return start


def _wire(w: PeopleWorld, key: int) -> str:
    return str(w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', key)[0][0])


def _forget(w: PeopleWorld, person: str, **request: Any) -> Any:
    with w.bound():
        return asyncio.run(forget.forget_person(w.project, person, ForgetRequest(**request)))


def _refused(w: PeopleWorld, person: str, **request: Any) -> RequestRejectedError:
    with pytest.raises(RequestRejectedError) as raised:
        _forget(w, person, **request)
    return raised.value


def _album(w: PeopleWorld, *people: int) -> None:
    rule = {
        'match': 'all',
        'rules': [
            {'field': 'person', 'op': 'contains_any', 'value': [_wire(w, p) for p in people]}
        ],
    }
    w.sql(
        'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, revision) '
        "VALUES (%s, 'album', 'smart_album', %s, 1, 1)",
        w.project,
        json.dumps(rule),
    )


def _library(w: PeopleWorld) -> tuple[int, int, int]:
    """Ada (faces on photos 1 to 3), Bea merged into Ada (photo 3 again and 4), Cy (photo 5)."""
    ada, bea, cy = w.person(), w.person(), w.person()
    for person, photos in ((ada, (1, 2, 3)), (bea, (3, 4)), (cy, (5,))):
        for face in put_faces(w, [(look(0), n) for n in photos]):
            w.assign(face, person)
    w.merge(bea, ada)
    w.fold([r[0] for r in w.sql('SELECT face_key FROM faces')])
    return ada, bea, cy


@pytest.mark.db
def test_a_dry_run_counts_the_faces_photos_and_rules_of_the_person_and_the_people_merged_into_it(
    world: PeopleWorld, started: AsyncMock
) -> None:
    w = world
    ada, bea, cy = _library(w)
    _album(w, bea)  # a rule naming a person merged into Ada
    _album(w, cy)
    _album(w, ada, cy)
    counted = _forget(w, _wire(w, ada), dry_run=True)
    assert (counted.n_faces, counted.n_photos, counted.n_rules, counted.n_memories) == (5, 4, 2, 0)
    assert counted.kept_for_models.n_photos == 0
    assert counted.job_id is None
    assert _forget(w, _wire(w, bea), dry_run=True) == counted  # a merged-away id is the live person
    started.assert_not_awaited()


@pytest.mark.db
def test_the_confirmed_count_starts_the_erasure_job_for_the_live_person(
    world: PeopleWorld, started: AsyncMock
) -> None:
    w = world
    ada, bea, _cy = _library(w)
    stale = _refused(w, _wire(w, ada), confirm_count=4)
    assert (stale.status_code, stale.detail['error']) == (409, 'confirm_mismatch')
    started.assert_not_awaited()
    done = _forget(w, _wire(w, bea), confirm_count=5)
    assert done.job_id == str(started.return_value.job.id)
    (call,) = started.await_args_list
    assert call.args[1:3] == ('library_erasure', w.project)
    assert call.kwargs['params'] == {
        'subject': 'person',
        'person_entity_id': _wire(w, ada),  # the live end of the chain, not the id asked for
        'keep_faces': False,
    }


@pytest.mark.db
def test_a_person_under_a_forget_is_in_use_and_an_unknown_one_is_not_found(
    world: PeopleWorld, started: AsyncMock
) -> None:
    w = world
    ada, _bea, _cy = _library(w)
    w.forget(ada)
    busy = _refused(w, _wire(w, ada), dry_run=True)
    assert (busy.status_code, busy.detail['error']) == (409, 'in_use')
    missing = _refused(w, str(uuid.uuid4()), dry_run=True)
    assert missing.status_code == 404
    started.assert_not_awaited()


@pytest.mark.db
def test_after_the_runner_the_person_is_not_found_and_the_others_are_kept(
    world: PeopleWorld, started: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    ada, bea, cy = _library(w)
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    person, ada_id = _wire(w, bea), _wire(w, ada)  # asked through the merged-away id
    _forget(w, person, confirm_count=5)
    job = uuid.uuid4()
    w.sql(
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test')",
        job,
        w.project,
    )
    params = started.await_args_list[0].kwargs['params']
    assert params['person_entity_id'] == ada_id
    with w.bound():
        asyncio.run(runner.erase_person(job, w.project, ada, keep_faces=False))
    for gone in (person, ada_id):
        refused = _refused(w, gone, dry_run=True)
        assert refused.status_code == 404
        with pytest.raises(RequestRejectedError) as raised, w.bound():
            w.run(lambda s, i=gone: listing.person_detail(s, w.project, i))
        assert raised.value.status_code == 404
    kept = _forget(w, _wire(w, cy), dry_run=True)
    assert (kept.n_faces, kept.n_photos) == (1, 1)
