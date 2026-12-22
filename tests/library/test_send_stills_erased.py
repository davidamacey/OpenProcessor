"""A video erased while a send lands its kept stills leaves none of them in the target.

Offline: the record, the front and the erasure are fakes. The statement that names the stills holds the
library's videos (``FOR KEY SHARE``, the same hold a copied page takes), and a video it no longer finds
has its copies erased by the erasure's own walk.
"""

from __future__ import annotations

import contextlib
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from jobs_fakes import FakeJobContext

from src.db.repos.video_still_reads import StillRow
from src.services.erasure import copies, runner
from src.services.library.video import send_stills as stills
from src.services.projects.combine import runs
from src.services.projects.combine.selection import SendSelection


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence


LIBRARY: Any = SimpleNamespace(id=uuid.UUID(int=1), slug='lib', lock_key=1)
TARGET: Any = SimpleNamespace(id=uuid.UUID(int=2), slug='cars', lock_key=2)
KEPT, ERASED = uuid.UUID(int=10), uuid.UUID(int=20)
ROWS = [
    StillRow(1, 4, KEPT, 1.0, 'store/a.jpg', 'aa' * 32, ()),
    StillRow(2, 7, ERASED, 2.0, 'store/b.jpg', 'bb' * 32, ()),
]
SEND = SendSelection((), include_items=False, existing_target=True, video_keys=(4, 7))


class _World:
    """The target's photos by content hash, the library's videos, and what was written and erased."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, videos: set[int]) -> None:
        self.videos = videos
        self.stored: dict[str, tuple[int, str]] = {}
        self.held: list[tuple[uuid.UUID, list[int]]] = []
        self.named: list[uuid.UUID] = []
        self.erased: list[tuple[uuid.UUID, str, list[uuid.UUID]]] = []
        self.finished: list[tuple[uuid.UUID, str]] = []
        self.forgot: list[list[str]] = []
        self.pages = [(list(ROWS), list(ROWS), (7, 2.0))]
        self.ingest_fails = False

        @contextlib.asynccontextmanager
        async def session() -> AsyncIterator[object]:
            yield object()

        @contextlib.asynccontextmanager
        async def tx(_session: Any, _project: Any) -> AsyncIterator[None]:
            yield

        async def read_page(*_a: Any) -> Any:
            return self.pages.pop(0) if self.pages else ([], [], None)

        async def held(_target: Any, shas: Sequence[str]) -> dict[str, tuple[int, str]]:
            return {s: self.stored[s] for s in shas if s in self.stored}

        async def land(_ctx: Any, _target: Any, fresh: Sequence[StillRow]) -> None:
            for n, row in enumerate(fresh):
                self.stored[row.still_sha256] = (100 + n, row.still_sha256[:32])
            if self.ingest_fails:
                raise RuntimeError('the engine went away')

        async def hold(_session: Any, source: uuid.UUID, keys: list[int]) -> set[int]:
            self.held.append((source, keys))
            return self.videos & set(keys)

        async def name(_session: Any, _project: uuid.UUID, rows: Sequence[Any]) -> None:
            self.named += [uuid.UUID(r.origin_image_id) for r in rows]

        async def project_of(project_id: uuid.UUID) -> Any:
            return SimpleNamespace(id=project_id, slug='lib')

        async def erase(job_id: uuid.UUID, library: Any, ids: Sequence[uuid.UUID], _e: Any) -> None:
            self.erased.append((job_id, library.slug, list(ids)))

        async def finish(job_id: uuid.UUID, kind: str) -> None:
            self.finished.append((job_id, kind))

        monkeypatch.setattr(stills, 'check_lease', lambda _ctx: None)
        monkeypatch.setattr(stills, 'async_session_factory', lambda: session)
        monkeypatch.setattr(stills, 'project_tx', tx)
        monkeypatch.setattr(stills, 'bind_project', lambda _p: contextlib.nullcontext())
        monkeypatch.setattr(stills, '_still_belongs', lambda _row, _key: True)
        monkeypatch.setattr(stills, '_read_page', read_page)
        monkeypatch.setattr(stills, '_held', held)
        monkeypatch.setattr(stills, '_land_and_ingest', land)
        monkeypatch.setattr(stills, 'insert_provenance', name)
        monkeypatch.setattr(runs, 'hold_source_photos', hold)
        monkeypatch.setattr(runner, 'project_of', project_of)
        monkeypatch.setattr(runner, 'finish', finish)
        monkeypatch.setattr(copies, 'erase_copies', erase)

        async def forget(_target: Any, shas: Sequence[str]) -> None:
            self.forgot.append(list(shas))

        monkeypatch.setattr(stills.source_hold, 'settle_stills', forget)

    async def send(self, ctx: FakeJobContext) -> stills.StillCounts:
        return await stills.send_stills(
            ctx,
            library=LIBRARY,
            target=TARGET,
            send=SEND,
        )


@pytest.mark.asyncio
async def test_a_video_erased_before_its_stills_are_named_leaves_none_in_the_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, videos={4})
    ctx = FakeJobContext()

    counts = await world.send(ctx)

    assert world.held == [(LIBRARY.id, [4, 7])]
    assert world.named == [KEPT, ERASED]  # named first, so the copy walk finds the erased one
    assert world.erased == [(ctx.job_id, 'lib', [ERASED])]
    assert world.finished == [(ctx.job_id, 'photos')]
    assert (counts.stills, counts.failed, counts.left_out) == (1, 0, {7})


@pytest.mark.asyncio
async def test_videos_still_there_are_held_and_nothing_is_erased(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, videos={4, 7})

    counts = await world.send(FakeJobContext())

    assert world.held == [(LIBRARY.id, [4, 7])]
    assert (world.erased, world.finished) == ([], [])
    assert (counts.stills, counts.failed, counts.left_out) == (2, 0, set())


@pytest.mark.asyncio
async def test_a_page_that_fails_after_storing_still_erases_the_erased_videos_stills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, videos={4})
    world.ingest_fails = True

    with pytest.raises(RuntimeError, match='engine went away'):
        await world.send(FakeJobContext())

    assert [ids for _job, _slug, ids in world.erased] == [[ERASED]]


@pytest.mark.asyncio
async def test_a_job_killed_while_landing_settles_that_page_when_it_resumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = _World(monkeypatch, videos={4})

    async def dies(*_a: Any) -> Any:
        raise SystemExit('worker killed')

    monkeypatch.setattr(stills, '_land_and_name', dies)
    first = FakeJobContext()
    with pytest.raises(SystemExit):
        await world.send(first)
    assert (world.named, world.erased) == ([], [])
    for row in ROWS:  # what the ingest had committed before the kill
        world.stored[row.still_sha256] = (row.photo_key, row.still_sha256[:32])

    resumed = FakeJobContext(job_id=first.job_id, resume_from=first.checkpoints[-1])
    await world.send(resumed)  # the erased video is in no page any more

    assert world.named == [KEPT, ERASED]
    assert world.erased == [(first.job_id, 'lib', [ERASED])]
    # what the ingest kept for a still with no row goes too (the removal asks the rows itself)
    assert world.forgot == [[r.still_sha256 for r in ROWS]]
