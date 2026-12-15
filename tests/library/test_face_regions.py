"""Names read from files: the page plan, the gates, the start after a photo run, and (``db`` marker,
pending the wave run) the whole import against a real library: a region matched to a detected face,
a region kept as a face of its own, a person found by name, a person's rejection that a re-run keeps,
and a second run that writes nothing."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.face_regions import FaceRow, PhotoRow
from src.domain.capture_metadata import CaptureMetadata
from src.domain.face_regions import REFUSED_SIZE_WORDS
from src.services.library.metadata import face_regions
from tests._fake_args import fake_job_context, fake_session


PROJECT = uuid.UUID('6f1d0c1e-2b0a-4c53-9a53-0d5f4b7c9e11')


def photo(key: int, *, width: int = 4000, height: int = 3000, frame: int = 1) -> PhotoRow:
    return PhotoRow(
        key, uuid.uuid5(PROJECT, f'photo{key}'), f'p/{key}.jpg', width, height, frame, 'done'
    )


def region(
    name: str,
    x: float,
    y: float = 0.3,
    *,
    w: float = 0.1,
    h: float = 0.2,
    applied: Any = (4000, 3000),
) -> dict[str, Any]:
    return {
        'name': name, 'source': 'mwg', 'x': x, 'y': y, 'w': w, 'h': h,
        'applied_w': None if applied is None else applied[0],
        'applied_h': None if applied is None else applied[1],
    }  # fmt: skip


def capture(*regions: dict[str, Any]) -> CaptureMetadata:
    return CaptureMetadata(exif_status='ok', face_regions=list(regions))


def face(photo_key: int, key: int, bbox: tuple[float, ...], state: str | None = None) -> FaceRow:
    return FaceRow(photo_key, key, uuid.uuid5(PROJECT, f'face{key}'), bbox, state, None)  # type: ignore[arg-type]


# the box of region('Alice', 0.25): centre (0.25, 0.3), 0.1 x 0.2
ALICE_BOX = (0.2, 0.2, 0.3, 0.4)


def test_a_region_takes_the_face_it_overlaps_and_another_is_a_face_of_its_own() -> None:
    plan, tally = face_regions.plan_page(
        [photo(1)],
        {1: capture(region('Alice', 0.25), region('Bob', 0.75))},
        {1: [face(1, 10, (0.21, 0.2, 0.31, 0.4))]},
    )
    assert [(f.face_key, n) for _p, f, n in plan.matches] == [(10, 'Alice')]
    assert [b.name for _p, b in plan.own] == ['Bob']
    assert plan.own[0][1].bbox == pytest.approx((0.7, 0.2, 0.8, 0.4))
    assert (tally.photos, tally.with_regions) == (1, 1)


def test_a_region_whose_size_does_not_match_the_photo_is_refused_and_counted() -> None:
    plan, tally = face_regions.plan_page(
        [photo(1)], {1: capture(region('Alice', 0.25, applied=(1000, 800)))}, {}
    )
    assert not plan.matches
    assert not plan.own
    assert tally.refused == 1
    assert tally.wire()['refused_words'] == REFUSED_SIZE_WORDS


def test_a_face_the_library_already_confirmed_is_left_alone() -> None:
    plan, tally = face_regions.plan_page(
        [photo(1)],
        {1: capture(region('Alice', 0.25))},
        {1: [face(1, 10, ALICE_BOX, state='confirmed')]},
    )
    assert not plan.matches
    assert not plan.own
    assert tally.kept == 1


def test_a_photo_with_no_answer_is_counted_unreadable_and_not_planned() -> None:
    plan, tally = face_regions.plan_page([photo(1), photo(2)], {2: capture()}, {})
    assert (tally.unreadable, tally.photos) == (1, 1)
    assert not plan.own


def test_the_names_of_a_page_are_keyed_by_their_folded_form() -> None:
    plan, _ = face_regions.plan_page(
        [photo(1)],
        {1: capture(region('  Zoë   Ann ', 0.25), region('zoë ann', 0.75))},
        {},
    )
    assert plan.names() == {'zoë ann': 'Zoë Ann'}


def test_the_operation_and_face_ids_follow_the_content() -> None:
    one, _ = face_regions.plan_page([photo(1)], {1: capture(region('Alice', 0.25))}, {})
    again, _ = face_regions.plan_page([photo(1)], {1: capture(region('Alice', 0.25))}, {})
    other, _ = face_regions.plan_page([photo(1)], {1: capture(region('Alicia', 0.25))}, {})
    assert face_regions.operation_id(PROJECT, one) == face_regions.operation_id(PROJECT, again)
    assert face_regions.operation_id(PROJECT, one) != face_regions.operation_id(PROJECT, other)
    (photo_row, box), (_p2, box2) = one.own[0], again.own[0]
    assert face_regions.face_id_of(photo_row.image_id, box) == face_regions.face_id_of(
        photo_row.image_id, box2
    )


def test_the_walk_stops_before_a_photo_the_detector_has_not_answered_for() -> None:
    rows = [photo(1), PhotoRow(2, uuid.uuid4(), 'p/2.jpg', 1, 1, 1, 'pending'), photo(3)]
    walk, stuck = face_regions._walkable(rows)
    assert [r.photo_key for r in walk] == [1]
    assert stuck


# ---- the gates and the start after a run ---------------------------------------------------------


class _Values(SimpleNamespace):
    pass


@pytest.fixture
def setting(monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    """``face_regions_import`` as the settings reader answers it, with no database."""
    state = {'import': False}

    @asynccontextmanager
    async def project_tx(_session: Any, _project: Any):
        yield

    @asynccontextmanager
    async def session():
        yield object()

    async def read_values(_session: Any, _project: Any) -> _Values:
        return _Values(face_regions_import=state['import'])

    monkeypatch.setattr(face_regions, 'project_tx', project_tx)
    monkeypatch.setattr(face_regions, 'async_session_factory', lambda: session)
    monkeypatch.setattr(face_regions, 'read_values', read_values)
    return state


@pytest.mark.asyncio
async def test_no_job_starts_while_the_setting_is_off(
    setting: dict[str, bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[tuple[Any, ...]] = []

    async def start(*args: Any, **kwargs: Any) -> bool:
        started.append((args, kwargs))
        return True

    monkeypatch.setattr(face_regions, 'start_job_or_busy', start)
    assert await face_regions.start_after_run(PROJECT, uuid.uuid4()) is False
    setting['import'] = True
    run = uuid.uuid4()
    assert await face_regions.start_after_run(PROJECT, run) is True
    assert started[0][0][:3] == (PROJECT, 'library_face_regions', f'library_face_regions:run:{run}')


@pytest.mark.asyncio
async def test_the_route_refuses_while_the_setting_is_off(setting: dict[str, bool]) -> None:
    with pytest.raises(RequestRejectedError) as refused:
        await face_regions.start_import(fake_session(object()), PROJECT)
    assert refused.value.status_code == 409
    assert 'Read face names from files' in str(refused.value.detail)


@pytest.mark.asyncio
async def test_a_library_photo_run_starts_the_region_job_with_no_route_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.library import stack_chain
    from src.services.library.metadata import chain as metadata_chain, motion_photos
    from src.services.library.people import chain as people_chain
    from src.tasks import jobs_c

    async def nothing(*_a: Any) -> bool:
        return False

    started: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def record(project: uuid.UUID, run: uuid.UUID) -> bool:
        started.append((project, run))
        return True

    for chain in (metadata_chain, people_chain, stack_chain, motion_photos):
        monkeypatch.setattr(chain, 'start_after_run', nothing)
    monkeypatch.setattr(face_regions, 'start_after_run', record)
    run = uuid.uuid4()
    await jobs_c._start_after_library_run(
        fake_job_context(SimpleNamespace(project_id=PROJECT, job_id=run))
    )
    assert started == [(PROJECT, run)]


def test_the_job_kind_runs_one_at_a_time_on_the_library_queue() -> None:
    from src.config.job_kinds import KINDS

    kind = KINDS[face_regions.KIND]
    assert kind.exclusive_group == 'library_face_regions'
    assert kind.project_scope == 'project'
