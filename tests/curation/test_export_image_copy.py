"""An export's resized or cropped image is the engine's derived file; a copy without a resize is a
file copy. Nothing in the export modules decodes a picture."""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image

from curation.open_vocab_fixtures import install_cutting_engine
from src.services.curation import derived_files
from src.services.curation.export_images import copy_export_images
from src.services.curation.export_support import ImageJob
from src.services.curation.export_writers import copy_single_class_images
from src.services.curation.ingest_gpu_decode import CALL_FAILED, EngineFailure


if TYPE_CHECKING:
    from curation.derived_fakes import CuttingDerivedEngine

IMAGE_ID = 'ab' * 16
OTHER_ID = 'cd' * 16


def _jpeg(size: tuple[int, int] = (80, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new('RGB', size, (200, 30, 30)).save(buf, format='JPEG')
    return buf.getvalue()


@pytest.fixture
def engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: Any
) -> CuttingDerivedEngine:
    return install_cutting_engine(tmp_path, monkeypatch)


def _job(photo_front: Any, name: str, dest: Path, image_id: str = IMAGE_ID, **kw: Any) -> ImageJob:
    src = photo_front.put(name, _jpeg())
    return ImageJob(src, str(dest), image_id, **kw)


@pytest.mark.asyncio
async def test_a_resized_copy_is_the_derived_whole_frame_cut(
    tmp_path: Path, photo_front: Any, engine: CuttingDerivedEngine
) -> None:
    dest = tmp_path / 'out' / 'a.jpg'
    job = _job(photo_front, 'a.jpg', dest)

    stats = await copy_export_images([job], resize_mode='aspect', image_size=40, max_workers=2)

    assert stats == {'attempted': 1, 'copied': 1, 'failed': 0, 'errors': []}
    [call] = engine.calls
    [cut] = call['derived'].cuts
    assert (cut.box, cut.max_side) == ((0.0, 0.0, 1.0, 1.0), 40)
    assert call['photo'].key.startswith('source/')
    stored = engine.store / 'projects' / '12' / 'derived' / 'crops' / IMAGE_ID / cut.name
    assert dest.read_bytes() == stored.read_bytes()
    with Image.open(dest) as out:
        assert out.size == (40, 20)


@pytest.mark.asyncio
async def test_a_copy_without_a_resize_is_a_file_copy_and_asks_no_engine(
    tmp_path: Path, photo_front: Any, engine: CuttingDerivedEngine
) -> None:
    dest = tmp_path / 'out' / 'a.jpg'
    job = _job(photo_front, 'a.jpg', dest)

    stats = await copy_export_images([job], resize_mode=None, image_size=640, max_workers=2)

    assert stats['copied'] == 1
    assert dest.read_bytes() == Path(job.src).read_bytes()
    assert engine.calls == []


@pytest.mark.asyncio
async def test_the_crops_of_one_photo_are_one_engine_call(
    tmp_path: Path, photo_front: Any, engine: CuttingDerivedEngine
) -> None:
    left, right = (0.0, 0.0, 0.5, 1.0), (0.5, 0.0, 1.0, 1.0)
    first = _job(photo_front, 'a.jpg', tmp_path / 'out' / 'l.jpg', box=left)
    second = ImageJob(first.src, str(tmp_path / 'out' / 'r.jpg'), IMAGE_ID, right)
    third = _job(photo_front, 'b.jpg', tmp_path / 'out' / 'o.jpg', OTHER_ID, box=left)

    stats = await copy_single_class_images(
        [first, second, third], max_workers=2, img_max_side=64, copy_images=True
    )

    assert stats['copied'] == 3
    boxes = sorted([c.box for c in call['derived'].cuts] for call in engine.calls)
    assert boxes == [[left], [left, right]]
    assert all(c.max_side == 64 for call in engine.calls for c in call['derived'].cuts)
    with Image.open(tmp_path / 'out' / 'l.jpg') as out:
        assert out.size == (40, 40)


@pytest.mark.asyncio
async def test_a_photo_that_cannot_be_cut_is_counted_failed_and_the_others_are_copied(
    tmp_path: Path, photo_front: Any, engine: CuttingDerivedEngine
) -> None:
    good = _job(photo_front, 'a.jpg', tmp_path / 'out' / 'a.jpg')
    gone = ImageJob(str(photo_front.root / 'gone.jpg'), str(tmp_path / 'out' / 'g.jpg'), OTHER_ID)

    stats = await copy_export_images(
        [good, gone], resize_mode='aspect', image_size=40, max_workers=2
    )

    assert (stats['attempted'], stats['copied'], stats['failed']) == (2, 1, 1)
    assert not (tmp_path / 'out' / 'g.jpg').exists()


@pytest.mark.asyncio
async def test_a_busy_engine_fails_the_export_it_is_not_a_failed_image(
    tmp_path: Path, photo_front: Any, engine: CuttingDerivedEngine
) -> None:
    engine.failure = EngineFailure(CALL_FAILED, 'busy')
    job = _job(photo_front, 'a.jpg', tmp_path / 'out' / 'a.jpg')

    with pytest.raises(derived_files.DerivedBusyError):
        await copy_export_images([job], resize_mode='aspect', image_size=40, max_workers=2)
