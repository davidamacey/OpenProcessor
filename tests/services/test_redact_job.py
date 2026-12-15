"""The job ``privacy_redact``: what it does with each copy it is given (plan 15 section 4.10).

The repository, the engine's frame, the store and the boxes are stood in for; the picture is drawn for real (Pillow,
the public sample picture)."""

from __future__ import annotations

import contextlib
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.outbound_copies import CopyRow
from src.db.repos.photo_reads import PhotoSource
from src.domain import redaction
from src.domain.outbound_keys import PICTURE_FILES
from src.schemas.curation.privacy_display import RedactBox
from src.services.curation.derived_files import (
    DerivedBusyError,
    DerivedRenderError,
    DerivedSourceChangedError,
)
from src.services.privacy import outbound, redact_job
from src.services.privacy.redact_boxes import PhotoRedaction


PROJECT = uuid.uuid4()
SAMPLE = Path(__file__).resolve().parents[1] / 'fixtures' / 'sample_image.jpg'
PHOTO = PhotoSource(7, 'a' * 32, 'store/x', 10, 'ab' * 8, 'cd' * 32, 640, 480)
BOX = RedactBox(kind='face', style='blur', box=[0.1, 0.1, 0.3, 0.3])
STYLES = 'face=blur;plate=show'


def _row(copy_key: int = 1, *, digest: str | None = None, state: str = 'pending') -> CopyRow:
    if digest is None:
        digest = redaction.box_digest(
            outbound.content_id(PHOTO),
            STYLES,
            redaction.REDACTION_VERSION,
            outbound.covered((BOX,)),
        )
    import datetime as dt

    return CopyRow(
        copy_key, uuid.UUID(int=copy_key), PHOTO.photo_key, 'pictures', 3, STYLES, digest,
        redaction.REDACTION_VERSION, state, None, None, None, dt.datetime.now(dt.UTC),
    )  # fmt: skip


class Store:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.deleted: list[str] = []

    def write_atomic(self, key: str, data: bytes) -> None:
        self.files[key] = data

    def delete_prefix(self, prefix: str) -> int:
        self.deleted.append(prefix)
        return 0


class World:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rows = [_row()]
        self.sources: dict[int, PhotoSource] = {PHOTO.photo_key: PHOTO}
        self.redaction = PhotoRedaction((BOX,), pending=False)
        self.store = Store()
        self.ended: list[tuple[str, int, dict[str, Any]]] = []
        self.deleted_rows: list[int] = []
        self.render_error: Exception | None = None
        self.ready_wins = True
        monkeypatch.setattr(redact_job, 'copies', SimpleNamespace(
            read_copies=self._read, mark_ready=self._ready, mark_failed=self._failed, delete_copies=self._delete,
        ))  # fmt: skip
        monkeypatch.setattr(redact_job.photo_reads, 'photo_sources_by_key', self._sources)
        monkeypatch.setattr(redact_job, 'redact_for_photos', self._boxes)
        monkeypatch.setattr(redact_job, 'bound_job_project', self._bound)
        monkeypatch.setattr(redact_job, 'build_rooted_store', lambda _roots: self.store)
        monkeypatch.setattr(redact_job, 'storage_root_paths', dict)
        monkeypatch.setattr(redact_job, 'current_project_key', lambda: 5)
        monkeypatch.setattr(redact_job, 'derived_photo', lambda _s: SimpleNamespace())
        monkeypatch.setattr(redact_job, 'whole_frame_store_key', self._frame_key)
        monkeypatch.setattr(redact_job, 'derived_bytes', lambda _k: SAMPLE.read_bytes())

    async def _read(self, _s: Any, _p: Any, keys: Any) -> list[CopyRow]:
        return [r for r in self.rows if r.copy_key in keys]

    async def _sources(self, _s: Any, _p: Any, _keys: Any) -> dict[int, PhotoSource]:
        return self.sources

    async def _boxes(self, _s: Any, _p: Any, keys: Any, _styles: Any) -> dict[int, PhotoRedaction]:
        return dict.fromkeys(keys, self.redaction)

    async def _ready(self, _s: Any, _p: Any, copy_key: int, **kw: Any) -> bool:
        self.ended.append(('ready', copy_key, kw))
        return self.ready_wins

    async def _failed(self, _s: Any, _p: Any, copy_key: int, reason: str) -> bool:
        self.ended.append(('failed', copy_key, {'reason': reason}))
        return True

    async def _delete(self, _s: Any, _p: Any, keys: Any) -> int:
        self.deleted_rows.extend(keys)
        return len(keys)

    async def _frame_key(self, _photo: Any, _side: int) -> str:
        if self.render_error is not None:
            raise self.render_error
        return 'store/projects/5/derived/x.jpg'

    @contextlib.asynccontextmanager
    async def _bound(self, _ctx: Any) -> Any:
        yield PROJECT

    def ctx(self, *keys: int) -> Any:
        @contextlib.asynccontextmanager
        async def session() -> Any:
            yield None

        return SimpleNamespace(
            params={'copy_keys': list(keys)},
            cancelled=lambda: False,
            session=session,
            job_id=uuid.uuid4(),
        )

    async def run(self, *keys: int) -> dict[str, int]:
        result = await redact_job.run_redact_job(self.ctx(*keys))
        assert result.result is not None
        return dict(result.result)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


@pytest.mark.asyncio
async def test_a_copy_is_drawn_written_under_its_folder_and_ended_ready(world: World) -> None:
    assert await world.run(1) == {'ready': 1, 'failed': 0, 'superseded': 0}
    folder = f'store/projects/5/derived/exports/outbound/{PHOTO.image_id}/{uuid.UUID(int=1).hex}/'
    assert sorted(world.store.files) == sorted(folder + name for name in PICTURE_FILES)
    ((outcome, key, fields),) = world.ended
    assert (outcome, key, fields['method']) == ('ready', 1, 'picture')
    assert fields['size'] == sum(len(d) for d in world.store.files.values())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'change',
    ['digest', 'photo_gone', 'unsettled'],
)
async def test_a_copy_that_no_longer_matches_is_superseded_and_nothing_is_written(
    world: World, change: str
) -> None:
    if change == 'digest':
        world.redaction = PhotoRedaction(
            (RedactBox(kind='face', style='blur', box=[0.5, 0.5, 0.7, 0.7]),), False
        )
    elif change == 'photo_gone':
        world.sources = {}
    else:
        world.redaction = PhotoRedaction((BOX,), pending=True)
    assert await world.run(1) == {'ready': 0, 'failed': 0, 'superseded': 1}
    assert world.deleted_rows == [1]
    assert world.store.files == {}
    assert world.ended == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('error', 'reason'),
    [
        (FileNotFoundError('gone'), redaction.FAILURE_SOURCE_MISSING),
        (RequestRejectedError(status_code=404, detail='x'), redaction.FAILURE_SOURCE_MISSING),
        (DerivedSourceChangedError('moved'), redaction.FAILURE_SOURCE_CHANGED),
        (DerivedRenderError('no file'), redaction.FAILURE_RENDER),
    ],
)
async def test_a_closed_failure_ends_the_row_failed_with_its_reason(
    world: World, error: Exception, reason: str
) -> None:
    world.render_error = error
    assert await world.run(1) == {'ready': 0, 'failed': 1, 'superseded': 0}
    assert world.ended == [('failed', 1, {'reason': reason})]
    assert world.store.files == {}


@pytest.mark.asyncio
async def test_a_frame_that_is_not_a_picture_ends_the_row_failed(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(redact_job, 'derived_bytes', lambda _k: b'not a picture')
    assert (await world.run(1))['failed'] == 1
    assert world.ended == [('failed', 1, {'reason': redaction.FAILURE_RENDER})]


@pytest.mark.asyncio
async def test_an_engine_that_is_busy_raises_so_the_job_is_tried_again_and_the_row_stays_pending(
    world: World,
) -> None:
    world.render_error = DerivedBusyError('busy')
    with pytest.raises(DerivedBusyError):
        await world.run(1)
    assert world.ended == []


@pytest.mark.asyncio
async def test_a_row_swept_while_its_files_were_written_has_its_folder_removed_again(
    world: World,
) -> None:
    world.ready_wins = False
    await world.run(1)
    assert world.store.deleted == [
        f'store/projects/5/derived/exports/outbound/{PHOTO.image_id}/{uuid.UUID(int=1).hex}'
    ]


@pytest.mark.asyncio
async def test_a_copy_another_job_made_ready_first_keeps_its_files(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The zip job and the picture job may meet on one copy: the one that loses the row must not remove the files."""

    async def lost(_s: Any, _p: Any, copy_key: int, **_kw: Any) -> bool:
        world.rows = [_row(copy_key, state='ready')]
        return False

    monkeypatch.setattr(redact_job.copies, 'mark_ready', lost)
    await world.run(1)
    assert world.store.deleted == []


@pytest.mark.asyncio
async def test_a_copy_that_is_already_ready_or_gone_is_left_alone(world: World) -> None:
    world.rows = [_row(1, state='ready')]
    assert await world.run(1, 2) == {'ready': 0, 'failed': 0, 'superseded': 0}
    assert world.store.files == {}
    assert world.ended == []
