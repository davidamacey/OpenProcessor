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

from src.config.job_kinds import library_people
from src.db.repos.face_cut_reads import FaceCut
from src.db.repos.photo_reads import PhotoSource
from src.services.curation.derived_files import CropCut, DerivedBusyError, DerivedPhoto
from src.services.face_identity import assignment, grouping
from src.services.library.people import face_thumbs, faces
from src.tasks.runtime.context import Paused, Yield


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


class Store:
    """Stands for the store read and the front's fingerprint: ``present`` holds the image ids whose tiles
    are cut, ``asked`` the photos each fingerprint call was made for."""

    def __init__(self) -> None:
        self.present: set[str] = set()
        self.reads = 0
        self.asked: list[list[str]] = []

    async def missing(
        self, items: Sequence[tuple[DerivedPhoto, Sequence[CropCut]]]
    ) -> list[list[CropCut]]:
        self.reads += 1
        return [[] if p.image_id in self.present else list(c) for p, c in items]

    async def with_content(self, photos: Sequence[DerivedPhoto]) -> list[DerivedPhoto | Exception]:
        self.asked.append([p.image_id for p in photos])
        return list(photos)


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Store:
    fake = Store()
    monkeypatch.setattr(face_thumbs, 'missing_cuts', fake.missing)
    monkeypatch.setattr(face_thumbs, 'photos_with_content', fake.with_content)
    return fake


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, store: Store) -> Engine:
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


def test_a_page_is_one_store_read_and_one_fingerprint_call_for_the_photos_with_a_tile_left(
    engine: Engine, store: Store
) -> None:
    store.present = {_source(2).image_id}
    page = [_cut(1, _source(1)), _cut(2, _source(2)), _cut(3, _source(3))]
    done = asyncio.run(face_thumbs.cut_faces(page))
    assert store.reads == 1
    assert store.asked == [[_source(1).image_id, _source(3).image_id]]
    assert [c[0].image_id for c in engine.calls] == [_source(1).image_id, _source(3).image_id]
    assert (done.faces, done.photos, done.skipped) == (3, 3, 0)


def test_a_page_whose_tiles_are_all_cut_asks_neither_the_front_nor_the_engine(
    engine: Engine, store: Store
) -> None:
    store.present = {_source(1).image_id}
    done = asyncio.run(face_thumbs.cut_faces([_cut(1, _source(1))]))
    assert store.asked == []
    assert engine.calls == []
    assert (done.faces, done.photos) == (1, 1)


def test_a_photo_the_front_cannot_read_is_skipped_and_the_rest_go_on(
    engine: Engine, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def gone_first(photos: Sequence[DerivedPhoto]) -> list[DerivedPhoto | Exception]:
        return [FileNotFoundError(photos[0].image_path), *photos[1:]]

    monkeypatch.setattr(face_thumbs, 'photos_with_content', gone_first)
    done = asyncio.run(face_thumbs.cut_faces([_cut(1, _source(1)), _cut(2, _source(2))]))
    assert [c[0].image_id for c in engine.calls] == [_source(2).image_id]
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


@pytest.mark.parametrize(('changed', 'builds'), [(5, 1), (0, 0)])
def test_a_grouping_run_starts_the_face_thumbnail_job_after_it(
    monkeypatch: pytest.MonkeyPatch, changed: int, builds: int
) -> None:
    """The thumbnail job always follows; the people graph build only when memberships changed. Neither
    start replaces the other."""
    started: list[tuple[uuid.UUID, uuid.UUID]] = []
    built: list[uuid.UUID] = []

    async def run(*_a: Any) -> dict[str, int]:
        return {'faces': 3, 'rows_changed': changed}

    async def start(project: uuid.UUID, parent: uuid.UUID) -> bool:
        started.append((project, parent))
        return True

    async def build(project: uuid.UUID, *_a: Any, **_k: Any) -> None:
        built.append(project)

    monkeypatch.setattr(grouping, 'bound_job_project', _bound)
    monkeypatch.setattr(grouping, 'run_grouping', run)
    monkeypatch.setattr(grouping, 'current_project_key', lambda: 1)
    monkeypatch.setattr(grouping, 'start_people_build', build)
    monkeypatch.setattr(grouping.face_thumbs, 'start_after_job', start)
    asyncio.run(grouping.run_group_job(_Ctx()))  # type: ignore[arg-type]
    assert started == [(uuid.UUID(int=7), _Ctx.job_id)]
    assert len(built) == builds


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


POOL = object()


class _RunCtx(_Ctx):
    """A job context for a whole run: it records the cursor, asks for the pool and ends a slice on cue."""

    project_slug = 'p'

    def __init__(self, resume_from: dict[str, Any] | None = None, slice_after: int | None = None):
        self.resume_from = resume_from
        self.slice_after = slice_after
        self.pages_read = 0
        self.checkpoints: list[dict[str, Any]] = []
        self.clients: list[str] = []
        self.pause = False

    def paused(self) -> bool:
        return self.pause

    def slice_due(self) -> bool:
        return self.slice_after is not None and self.pages_read >= self.slice_after

    @asynccontextmanager
    async def session(self) -> Any:
        self.pages_read += 1
        yield object()

    async def checkpoint(self, cursor: dict[str, Any]) -> None:
        self.checkpoints.append(cursor)

    async def client(self, name: str) -> object:
        self.clients.append(name)
        return POOL


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The loop of ``run_job`` over four pages of two faces (keys 1..8) with a stand-in cut.

    ``seen`` holds, per cut, the first face key and the engine pool the readers would find."""
    seen: dict[str, Any] = {'cuts': [], 'after': []}

    async def values(_project: uuid.UUID) -> dict[str, Any]:
        return {}

    async def page(_session: Any, _project: uuid.UUID, *, after: int, limit: int) -> list[FaceCut]:
        seen['after'].append(after)
        return [_cut(k, _source(k)) for k in range(after + 1, min(after + 3, 9))]

    async def cut(cuts: Sequence[FaceCut]) -> face_thumbs.Counts:
        from src.app.resources import AppResources

        seen['cuts'].append((cuts[0].face_key, AppResources.frame_engine_pool))
        return face_thumbs.Counts(faces=len(cuts), photos=len(cuts))

    monkeypatch.setattr(face_thumbs, 'bound_job_project', _bound)
    monkeypatch.setattr(face_thumbs.face_switch, 'library_values', values)
    monkeypatch.setattr(face_thumbs.face_switch, 'faces_on', lambda _v: True)
    monkeypatch.setattr(face_thumbs.reads, 'faces_to_cut', page)
    monkeypatch.setattr(face_thumbs, 'PAGE_FACES', 2)
    monkeypatch.setattr(face_thumbs, 'cut_faces', cut)
    return seen


def test_a_run_opens_one_engine_pool_and_every_cut_of_it_uses_that_pool(
    run: dict[str, Any],
) -> None:
    from src.app.resources import AppResources

    ctx = _RunCtx()
    result = asyncio.run(face_thumbs.run_job(ctx))  # type: ignore[arg-type]
    assert ctx.clients == [face_thumbs.ENGINE_CLIENT]
    assert [pool for _, pool in run['cuts']] == [POOL] * 4
    assert AppResources.frame_engine_pool is None
    assert result == {'faces': 8, 'photos': 8, 'skipped': 0, 'face_key_max': 8}


def test_a_run_yields_after_its_slice_with_its_cursor_and_the_next_delivery_goes_on_from_it(
    run: dict[str, Any],
) -> None:
    first = _RunCtx(slice_after=2)
    outcome = asyncio.run(face_thumbs.run_job(first))  # type: ignore[arg-type]
    assert isinstance(outcome, Yield)
    assert first.checkpoints[-1] == {
        'after': 4,
        'counts': {'faces': 4, 'photos': 4, 'skipped': 0},
    }
    run['after'].clear()
    second = _RunCtx(resume_from=first.checkpoints[-1])
    result = asyncio.run(face_thumbs.run_job(second))  # type: ignore[arg-type]
    assert run['after'][0] == 4
    assert result == {'faces': 8, 'photos': 8, 'skipped': 0, 'face_key_max': 8}


def test_a_pause_returns_at_a_page_boundary_and_keeps_the_cursor(run: dict[str, Any]) -> None:
    ctx = _RunCtx()
    ctx.pause = True
    assert isinstance(asyncio.run(face_thumbs.run_job(ctx)), Paused)  # type: ignore[arg-type]
    assert run['cuts'] == []


def test_the_job_kind_is_sliced_so_it_cannot_hold_the_library_worker_for_a_whole_run() -> None:
    kind = next(k for k in library_people.KINDS if k.name == face_thumbs.KIND)
    assert kind.pausable
    assert kind.slice_s is not None
    assert kind.soft_limit_s > kind.slice_s
