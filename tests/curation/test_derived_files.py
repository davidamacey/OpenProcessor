"""Derived files for readers: store keys, render on a miss, and the one path function."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pytest

from src.app.resources import AppResources
from src.clients.frame_engine import EngineAnswer
from src.domain import derived_keys, frame_engine_wire as wire
from src.services.curation import derived_files
from src.services.curation.derived_files import (
    CropCut,
    DerivedBusyError,
    DerivedPhoto,
    DerivedRenderError,
    crop_store_key,
    crop_store_keys,
    derived_bytes,
    rendition_store_key,
    served_file,
)
from src.services.curation.ingest_gpu_decode import CALL_FAILED, DERIVED_FAILED, EngineFailure


if TYPE_CHECKING:
    from pathlib import Path

    from src.domain.content_ref import PhotoFile

IMAGE_ID = 'ab' * 16
PROJECT_KEY = 12
BOX = (0.1, 0.2, 0.5, 0.6)


@dataclass
class FakeEngine:
    """Stands in for ``call_engine``: records each call and writes the files it was asked for."""

    store: Path
    calls: list[dict[str, Any]] = field(default_factory=list)
    failure: EngineFailure | None = None
    skip_writes: bool = False

    async def __call__(
        self,
        pool: object,
        photo: PhotoFile,
        plan: wire.EnginePlan,
        boxes: object = None,
        *,
        caller: str,
        derived: wire.DerivedSpec,
    ) -> EngineAnswer | EngineFailure:
        self.calls.append({'photo': photo, 'plan': plan, 'derived': derived, 'caller': caller})
        if self.failure is not None:
            return self.failure
        names = [c.name for c in derived.cuts] + [
            derived_keys.rendition_file_name(r) for r in derived.renditions
        ]
        for cut in derived.cuts:
            self._write('crops', cut.name)
        for rendition in derived.renditions:
            self._write('thumbs', derived_keys.rendition_file_name(rendition))
        shown = [] if self.skip_writes else [n.encode() for n in names]
        return EngineAnswer(wire.STATUS_OK, 'gpu', {}, {wire.DERIVED_NAMES: shown})

    def _write(self, kind: str, name: str) -> None:
        if self.skip_writes:
            return
        folder = self.store / 'projects' / str(PROJECT_KEY) / 'derived' / kind / IMAGE_ID
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b'\xff\xd8jpeg')


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / 'store'
    root.mkdir()
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{root}')
    monkeypatch.setattr(derived_files, 'current_project_key', lambda: PROJECT_KEY)
    return root


@pytest.fixture
def engine(store: Path, monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    fake = FakeEngine(store)
    monkeypatch.setattr(derived_files, 'call_engine', fake)
    monkeypatch.setattr(AppResources, 'frame_engine_pool', object())
    return fake


@pytest.fixture
def photo(photo_front: Any) -> DerivedPhoto:
    return DerivedPhoto(IMAGE_ID, photo_front.put('a.jpg', b'photo bytes'))


def _present(store: Path, kind: str, name: str) -> Path:
    folder = store / 'projects' / str(PROJECT_KEY) / 'derived' / kind / IMAGE_ID
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(b'\xff\xd8here')
    return folder / name


@pytest.mark.asyncio
async def test_a_crop_that_is_stored_makes_no_engine_call(
    store: Path, engine: FakeEngine, photo: DerivedPhoto
) -> None:
    _present(store, 'crops', derived_keys.crop_name(BOX))
    key = await crop_store_key(photo, BOX)
    assert (
        key
        == f'store/projects/{PROJECT_KEY}/derived/crops/{IMAGE_ID}/{derived_keys.crop_name(BOX)}'
    )
    assert engine.calls == []


@pytest.mark.asyncio
async def test_a_thumbnail_that_is_stored_makes_no_engine_call(
    store: Path, engine: FakeEngine, photo: DerivedPhoto
) -> None:
    _present(store, 'thumbs', 'grid_360.jpg')
    key = await rendition_store_key(photo, 160)
    assert key.endswith(f'derived/thumbs/{IMAGE_ID}/grid_360.jpg')
    assert engine.calls == []


@pytest.mark.asyncio
async def test_a_crop_miss_asks_the_engine_once_with_no_branch_and_the_one_cut(
    engine: FakeEngine, photo: DerivedPhoto, photo_front: Any
) -> None:
    key = await crop_store_key(photo, BOX, pad=0.6, min_side=320, max_side=1024)
    [call] = engine.calls
    assert json.loads(call['plan'].to_json()) == {
        'version': 1,
        'branches': [],
        'crops': 'none',
    }
    sent: PhotoFile = call['photo']
    assert sent.key == 'source/source_root/a.jpg'
    assert sent.content.size == len(b'photo bytes')
    spec: wire.DerivedSpec = call['derived']
    assert spec.project_key == PROJECT_KEY
    assert spec.image_id == IMAGE_ID
    assert not spec.crops
    assert spec.renditions == ()
    [cut] = spec.cuts
    assert (cut.box, cut.pad, cut.min_side, cut.max_side) == (BOX, 0.6, 320, 1024)
    assert key.endswith(derived_keys.crop_name(BOX, 0.6, 320, 1024))
    assert derived_bytes(key) == b'\xff\xd8jpeg'


@pytest.mark.parametrize(
    ('size', 'rendition'),
    [
        (32, 'grid_360'),
        (160, 'grid_360'),
        (360, 'grid_360'),
        (512, 'mid_720'),
        (2000, 'preview_1600'),
    ],
)
@pytest.mark.asyncio
async def test_a_thumbnail_size_maps_to_the_smallest_rendition_at_least_as_large(
    engine: FakeEngine, photo: DerivedPhoto, size: int, rendition: str
) -> None:
    key = await rendition_store_key(photo, size)
    assert key.endswith(f'/{rendition}.jpg')
    [call] = engine.calls
    assert call['derived'].renditions == (rendition,)
    assert call['derived'].cuts == ()


@pytest.mark.parametrize('reason', [CALL_FAILED, DERIVED_FAILED, 'gpu_memory'])
@pytest.mark.asyncio
async def test_a_busy_engine_is_a_busy_error_with_a_retry_time(
    engine: FakeEngine, photo: DerivedPhoto, reason: str
) -> None:
    engine.failure = EngineFailure(reason, 'busy')
    with pytest.raises(DerivedBusyError) as raised:
        await crop_store_key(photo, BOX)
    assert raised.value.retry_after > 0


@pytest.mark.asyncio
async def test_an_engine_that_cannot_read_the_photo_is_a_render_error(
    engine: FakeEngine, photo: DerivedPhoto
) -> None:
    engine.failure = EngineFailure('corrupt', 'cannot decode')
    with pytest.raises(DerivedRenderError):
        await rendition_store_key(photo, 100)


@pytest.mark.asyncio
async def test_an_answer_without_the_file_is_a_render_error(
    engine: FakeEngine, photo: DerivedPhoto
) -> None:
    engine.skip_writes = True
    with pytest.raises(DerivedRenderError):
        await crop_store_key(photo, BOX)


@pytest.mark.asyncio
async def test_a_missing_original_is_file_not_found(
    engine: FakeEngine, photo: DerivedPhoto, photo_front: Any
) -> None:
    gone = DerivedPhoto(IMAGE_ID, str(photo_front.root / 'gone.jpg'))
    with pytest.raises(FileNotFoundError):
        await crop_store_key(gone, BOX)
    assert engine.calls == []


@pytest.mark.asyncio
async def test_crop_store_keys_asks_once_for_the_missing_cuts_and_keeps_the_order(
    store: Path, engine: FakeEngine, photo: DerivedPhoto
) -> None:
    cuts = [
        CropCut((0.1, 0.1, 0.2, 0.2)),
        CropCut((0.3, 0.3, 0.4, 0.4)),
        CropCut((0.5, 0.5, 0.6, 0.6), pad=0.6, min_side=320, max_side=1024),
    ]
    _present(store, 'crops', cuts[1].name)
    keys = await crop_store_keys(photo, cuts)
    [call] = engine.calls
    assert [c.box for c in call['derived'].cuts] == [cuts[0].box, cuts[2].box]
    assert [k.rsplit('/', 1)[1] for k in keys] == [c.name for c in cuts]


@pytest.mark.asyncio
async def test_more_than_512_missing_cuts_go_in_calls_of_at_most_512(
    engine: FakeEngine, photo: DerivedPhoto
) -> None:
    cuts = [CropCut((i / 10000, 0.1, i / 10000 + 0.01, 0.2)) for i in range(1, 1101)]
    keys = await crop_store_keys(photo, cuts)
    assert [len(c['derived'].cuts) for c in engine.calls] == [512, 512, 76]
    assert len(keys) == 1100
    assert len(set(keys)) == 1100


@pytest.mark.asyncio
async def test_two_cuts_with_one_name_are_asked_once(
    engine: FakeEngine, photo: DerivedPhoto
) -> None:
    keys = await crop_store_keys(photo, [CropCut(BOX), CropCut(BOX)])
    assert keys[0] == keys[1]
    [call] = engine.calls
    assert len(call['derived'].cuts) == 1


def test_served_file_is_the_path_of_a_stored_key_and_refuses_other_keys(store: Path) -> None:
    path = _present(store, 'crops', derived_keys.crop_name(BOX))
    key = f'store/projects/{PROJECT_KEY}/derived/crops/{IMAGE_ID}/{path.name}'
    assert served_file(key) == path
    for outside in (
        f'store/projects/{PROJECT_KEY}/originals/ab/{"ab" * 32}',
        'source/source_root/a.jpg',
        'projects/default/uploads/x.jpg',
    ):
        with pytest.raises(ValueError, match='not a derived file key'):
            served_file(outside)
        with pytest.raises(ValueError, match='not a derived file key'):
            derived_bytes(outside)
