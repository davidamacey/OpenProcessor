"""A dataset scan asks the Rust front for the sizes a format does not declare: one batched
``fingerprint`` call per scan, never one per image, and none when every size is declared."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.dataset_import.annotation_fixtures import kitti_line, write_kitti
from src.clients.photo_path_errors import PhotoPathError
from src.services.curation.dataset_import.options import DatasetSource
from src.services.curation.dataset_import.scan import scan_dataset


if TYPE_CHECKING:
    from pathlib import Path


def _calls(front: Any) -> list[list[str]]:
    return [keys for name, keys in front.calls if name == 'fingerprint']


def _kitti(front: Any, stems: list[str]) -> Path:
    root = front.root / 'ds'
    lines = [kitti_line('Car', (20, 10, 100, 60))]
    write_kitti(root, dict.fromkeys(stems, lines), size=(200, 100))
    return root


async def _scan(root: Path):
    return await scan_dataset(DatasetSource(path=str(root)), path_guard=lambda _p: True)


@pytest.mark.asyncio
async def test_kitti_asks_the_front_once_for_all_its_images(photo_front: Any) -> None:
    root = _kitti(photo_front, ['000001', '000002', '000003'])

    scan = await _scan(root)

    calls = _calls(photo_front)
    assert len(calls) == 1
    assert photo_front.sized == calls  # the scan reads sizes: the call asks for them
    assert sorted(calls[0]) == [f'source/source_root/ds/image_2/{n:06d}.png' for n in (1, 2, 3)]
    assert scan.entries[0].boxes[0].bbox_norm == pytest.approx((0.10, 0.10, 0.50, 0.60))
    assert len(scan.entries) == 3


@pytest.mark.asyncio
async def test_an_image_the_front_cannot_read_is_unreadable_and_the_rest_are_kept(
    photo_front: Any,
) -> None:
    root = _kitti(photo_front, ['000001', '000002'])
    real = photo_front.fingerprint

    async def answer(keys: Any, **kwargs: Any) -> Any:
        out = await real(keys, **kwargs)
        return [
            PhotoPathError(k, 'not_readable', 'no header') if k.endswith('000002.png') else o
            for k, o in zip(keys, out, strict=True)
        ]

    photo_front.fingerprint = answer

    scan = await _scan(root)

    assert [e.source_stem for e in scan.entries] == ['000001']
    unreadable = [i for i in scan.issues.issues() if i.code == 'image_unreadable']
    assert len(unreadable) == 1


@pytest.mark.asyncio
async def test_a_dataset_that_declares_every_size_makes_no_front_call(photo_front: Any) -> None:
    from curation.dataset_import.native_fixtures import voc_object, write_voc

    root = photo_front.root / 'voc'
    write_voc(root, {'a': [voc_object('dog', (21, 1, 100, 50))]}, size=(200, 100))

    scan = await _scan(root)

    assert scan.format == 'voc'
    assert len(scan.entries) == 1
    assert _calls(photo_front) == []
