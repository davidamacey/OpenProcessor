"""An export with ``copy_images=True`` copies the picture of a record photo.

The manifest names each photo by its storage key (``source/...`` for a photo under a source root,
``store/projects/<key>/originals/...`` for a kept original), never by a file path. The three
callers of the copy plan (multi-class labels, multi-class negative frames, single-class labels)
resolve that key through the store's resolver, :func:`src.clients.photo_path_keys.key_path`.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from curation.dataset_import.op_export_fixtures import config, export_source, item, multi_registry
from curation.export_fakes import make_item, single_class_service
from curation.open_vocab_fixtures import install_cutting_engine
from src.clients import photo_path_keys
from src.config.storage import store_local_dir
from src.services.curation.export import GenericYoloExportService
from src.services.curation.export_images import image_file_stem
from src.services.curation.export_models import SingleClassExportProfile


pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures('export_store')]

SHA = 'ab' + '0' * 62
KEPT_KEY = f'store/projects/1/originals/ab/{SHA}'
PICTURE = io.BytesIO()
Image.new('RGB', (64, 48), (9, 80, 200)).save(PICTURE, format='JPEG')
JPEG = PICTURE.getvalue()


def _source_key(photo_front: Any, name: str) -> str:
    """The key of a photo written under the source root."""
    return photo_path_keys.file_key(photo_front.put(name, JPEG))


def _kept_key() -> str:
    """The key of a kept original of project 1, written to the store the test points at."""
    store = store_local_dir()
    assert store is not None
    kept = store / 'projects' / '1' / 'originals' / 'ab' / SHA
    kept.parent.mkdir(parents=True)
    kept.write_bytes(JPEG)
    return KEPT_KEY


def _images(export_dir: Path) -> list[Path]:
    return sorted(p for p in (export_dir / 'images').glob('*/*') if p.is_file())


@pytest.fixture
def cutting_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine a single-class copy cuts with (it moves the test's store to ``tmp_path/store``)."""
    install_cutting_engine(tmp_path, monkeypatch)


@pytest.fixture(params=['source', 'kept_original'])
def photo_key(request: pytest.FixtureRequest, photo_front: Any, cutting_engine: None) -> str:
    if request.param == 'source':
        return _source_key(photo_front, 'a.jpg')
    return _kept_key()


async def test_multi_class_copies_the_picture_of_a_record_photo(
    tmp_path: Path, photo_key: str
) -> None:
    docs = {'c0': item('c0', 'img0', 0, 'car', [0.1, 0.1, 0.5, 0.5], image_path=photo_key)}
    service = GenericYoloExportService(
        export_source(docs, None),
        config=config(tmp_path),
        registry=multi_registry(tmp_path / 'reg', ['car', 'truck']),
    )

    result = await service.export_dataset(version_tag='fx', copy_images=True)

    [copied] = _images(Path(result.export_dir))
    assert copied.read_bytes() == JPEG


async def test_a_key_that_resolves_to_no_file_leaves_that_image_out(
    tmp_path: Path, photo_front: Any
) -> None:
    present = _source_key(photo_front, 'a.jpg')
    docs = {
        'c0': item('c0', 'img0', 0, 'car', [0.1, 0.1, 0.5, 0.5], image_path=present),
        'c1': item('c1', 'img1', 0, 'car', [0.1, 0.1, 0.5, 0.5], image_path='source/source_root/x'),
        'c2': item('c2', 'img2', 0, 'car', [0.1, 0.1, 0.5, 0.5], image_path='not a key'),
    }
    service = GenericYoloExportService(
        export_source(docs, None),
        config=config(tmp_path),
        registry=multi_registry(tmp_path / 'reg', ['car', 'truck']),
    )

    result = await service.export_dataset(version_tag='fx', copy_images=True)

    assert len(_images(Path(result.export_dir))) == 1
    assert len(list((Path(result.export_dir) / 'labels').glob('*/*.txt'))) == 1
    assert (result.image_count, result.images_not_copied) == (1, 2)


async def test_multi_class_negative_frame_copies_the_picture_of_a_record_photo(
    tmp_path: Path, photo_key: str
) -> None:
    docs = {
        f'c{k}': item(
            f'c{k}',
            f'img{k}',
            k % 2,
            ['car', 'truck'][k % 2],
            [0.1, 0.1, 0.5, 0.5],
            image_path=photo_key,
        )
        for k in range(10)
    }
    negative = {'image_id': 'neg', 'image_path': photo_key, 'negative_for': ['car', 'truck']}
    negative['import_label_state'] = 'negative'
    service = GenericYoloExportService(
        export_source(docs, {'neg': negative}),
        config=config(tmp_path),
        registry=multi_registry(tmp_path / 'reg', ['car', 'truck']),
    )

    result = await service.export_dataset(version_tag='fx', copy_images=True)

    stem = image_file_stem('neg')
    [frame] = [p for p in _images(Path(result.export_dir)) if p.stem == stem]
    assert frame.read_bytes() == JPEG


async def test_single_class_copies_the_picture_of_a_record_photo(
    tmp_path: Path, photo_key: str
) -> None:
    doc = {**make_item(0, 0), 'image_id': 'ab' * 16, 'image_path': photo_key}
    profile = SingleClassExportProfile(class_ids=(0,), name='regions')
    service = single_class_service(tmp_path, [doc], profile)

    result = await service.export(version_tag='v1', empty_bg_ratio=0.0, copy_images=True)

    [copied] = _images(Path(result.export_dir))
    with Image.open(copied) as cut:  # the engine's whole-frame cut, not a byte copy
        assert cut.size == (64, 48)
