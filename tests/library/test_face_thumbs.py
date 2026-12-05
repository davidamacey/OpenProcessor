"""The face thumbnail job: every face a screen shows has its crop in the store before anyone looks.

The engine is stood in for (``crop_store_keys``); what is checked is which cuts are asked, in how many
calls, from which picture, and that the people jobs start the job when they place faces.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos.face_cut_reads import FaceCut
from src.db.repos.photo_reads import PhotoSource
from src.services.curation.derived_files import CropCut, DerivedBusyError, DerivedPhoto
from src.services.face_identity import assignment, grouping
from src.services.library.people import face_thumbs, faces


if TYPE_CHECKING:
    from collections.abc import Sequence

BOX_A = (0.30, 0.10, 0.50, 0.40)
BOX_B = (0.60, 0.20, 0.70, 0.30)


def _source(n: int, kind: str = 'photo') -> PhotoSource:
    return PhotoSource(n, uuid.UUID(int=n).hex, f'photos/{n}.jpg', 10, 'aa', 'bb', 100, 100, kind)


def _cut(key: int, photo: PhotoSource, box: Any = BOX_A, still: str | None = None) -> FaceCut:
    return FaceCut(key, box, photo, still)


class Engine:
    """Stands for ``crop_store_keys``: records each call."""

    def __init__(self, busy_first: int = 0) -> None:
        self.calls: list[tuple[DerivedPhoto, list[CropCut]]] = []
        self.busy_first = busy_first

    async def __call__(self, photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
        self.calls.append((photo, list(cuts)))
        if len(self.calls) <= self.busy_first:
            raise DerivedBusyError('busy')
        return [f'store/{c.name}' for c in cuts]


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Engine:
    fake = Engine()
    monkeypatch.setattr(face_thumbs, 'crop_store_keys', fake)
    monkeypatch.setattr(
        face_thumbs,
        'derived_photo',
        lambda s: DerivedPhoto(s.image_id, s.storage_key, media_kind=s.media_kind),
    )
    monkeypatch.setattr(face_thumbs, 'RETRY_AFTER_SECONDS', 0)
    return fake


def test_a_photo_with_two_faces_is_one_engine_call_with_the_cuts_the_route_names(
    engine: Engine,
) -> None:
    photo = _source(1)
    done = asyncio.run(face_thumbs.cut_faces([_cut(1, photo), _cut(2, photo, BOX_B)]))
    [(sent, cuts)] = engine.calls
    assert sent.image_id == photo.image_id
    assert [c.name for c in cuts] == [faces.face_cut(BOX_A).name, faces.face_cut(BOX_B).name]
    assert (done.faces, done.photos, done.skipped) == (2, 1, 0)


def test_two_photos_are_two_calls_in_the_order_of_the_faces(engine: Engine) -> None:
    asyncio.run(face_thumbs.cut_faces([_cut(1, _source(1)), _cut(2, _source(2))]))
    assert [c[0].image_id for c in engine.calls] == [_source(1).image_id, _source(2).image_id]


def test_a_video_face_is_cut_from_its_kept_still_and_one_without_a_still_is_skipped(
    engine: Engine,
) -> None:
    video = _source(3, 'video')
    done = asyncio.run(
        face_thumbs.cut_faces([_cut(1, video, still='stills/3/1.jpg'), _cut(2, video)])
    )
    [(sent, cuts)] = engine.calls
    assert (sent.image_path, sent.media_kind) == ('stills/3/1.jpg', 'photo')
    assert len(cuts) == 1
    assert (done.faces, done.skipped) == (1, 1)


def test_a_busy_engine_is_waited_for_a_bounded_number_of_tries(engine: Engine) -> None:
    engine.busy_first = 2
    asyncio.run(face_thumbs.cut_faces([_cut(1, _source(1))]))
    assert len(engine.calls) == 3
    engine.calls.clear()
    engine.busy_first = 1000
    with pytest.raises(DerivedBusyError):
        asyncio.run(face_thumbs.cut_faces([_cut(1, _source(1))]))
    assert len(engine.calls) == face_thumbs.BUSY_ATTEMPTS


def test_a_photo_that_is_gone_is_skipped_and_the_rest_go_on(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def gone_first(photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
        if not engine.calls:
            engine.calls.append((photo, list(cuts)))
            raise FileNotFoundError(photo.image_path)
        return await engine(photo, cuts)

    monkeypatch.setattr(face_thumbs, 'crop_store_keys', gone_first)
    done = asyncio.run(face_thumbs.cut_faces([_cut(1, _source(1)), _cut(2, _source(2))]))
    assert (done.faces, done.skipped) == (1, 1)


class _Ctx:
    """Enough of a job context for the two people jobs: a session that is never read, a job id."""

    job_id = uuid.UUID(int=99)
    project_id = uuid.UUID(int=7)

    def cancelled(self) -> bool:
        return False

    @asynccontextmanager
    async def session(self) -> Any:
        yield object()

    async def progress(self, *_a: Any, **_k: Any) -> None:
        return None


@asynccontextmanager
async def _bound(_ctx: Any) -> Any:
    yield uuid.UUID(int=7)


def test_a_grouping_run_starts_the_face_thumbnail_job_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def run(*_a: Any) -> dict[str, int]:
        return {'faces': 3}

    async def start(project: uuid.UUID, parent: uuid.UUID) -> bool:
        started.append((project, parent))
        return True

    monkeypatch.setattr(grouping, 'bound_job_project', _bound)
    monkeypatch.setattr(grouping, 'run_grouping', run)
    monkeypatch.setattr(grouping, 'current_project_key', lambda: 1)
    monkeypatch.setattr(grouping.face_thumbs, 'start_after_job', start)
    asyncio.run(grouping.run_group_job(_Ctx()))  # type: ignore[arg-type]
    assert started == [(uuid.UUID(int=7), _Ctx.job_id)]


@pytest.mark.parametrize(('placed', 'starts'), [(4, 1), (0, 0)])
def test_an_assignment_that_placed_faces_starts_the_face_thumbnail_job(
    monkeypatch: pytest.MonkeyPatch, placed: int, starts: int
) -> None:
    started: list[uuid.UUID] = []
    pages = [[11], []]

    async def pending(*_a: Any, **_k: Any) -> list[int]:
        return pages.pop(0)

    async def assign(*_a: Any) -> assignment.AssignOutcome:
        return assignment.AssignOutcome(skipped=False, photos=1, faces=placed, accepted=placed)

    async def start(_project: uuid.UUID, parent: uuid.UUID) -> bool:
        started.append(parent)
        return True

    async def values(_project: uuid.UUID) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(assignment, 'bound_job_project', _bound)
    monkeypatch.setattr(assignment.face_switch, 'library_values', values)
    monkeypatch.setattr(assignment.face_switch, 'faces_on', lambda _v: True)
    monkeypatch.setattr(assignment.repo, 'pending_photos', pending)
    monkeypatch.setattr(assignment, 'assign_new_faces', assign)
    monkeypatch.setattr(assignment.face_thumbs, 'start_after_job', start)
    asyncio.run(assignment.run_assign_job(_Ctx()))  # type: ignore[arg-type]
    assert len(started) == starts
