"""The print export: the cut of each slot's crop, the render document, the job and the routes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from src.services.curation.derived_files import CropCut, DerivedBusyError, DerivedPhoto
from src.services.library.render import crops


if TYPE_CHECKING:
    from collections.abc import Sequence

BOX_A = (0.1, 0.1, 0.6, 0.4)
BOX_B = (0.2, 0.15, 0.7, 0.45)


class Engine:
    """Stands for ``crop_store_keys``: records each call and names a file per cut."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[CropCut]]] = []

    async def __call__(self, photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
        self.calls.append((photo.image_id, list(cuts)))
        return [f'store/{photo.image_id}/{c.name}' for c in cuts]


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Engine:
    fake = Engine()
    monkeypatch.setattr(crops, 'crop_store_keys', fake)
    monkeypatch.setattr(crops, 'served_file', lambda key: Path('/files') / key)
    monkeypatch.setattr(crops, 'RETRY_AFTER_SECONDS', 0)
    return fake


def _want(image_id: str, box: tuple[float, float, float, float], side: int) -> crops.CutWant:
    return crops.CutWant(DerivedPhoto(image_id, f'/photos/{image_id}.jpg'), box, side)


def test_each_want_is_cut_at_its_own_side_and_a_photo_is_one_engine_call(engine: Engine) -> None:
    wants = [_want('a', BOX_A, 1800), _want('b', BOX_B, 1200), _want('a', BOX_B, 3000)]
    made = asyncio.run(crops.cut_files(wants))
    assert [call[0] for call in engine.calls] == ['a', 'b']
    assert [(c.box, c.max_side) for c in engine.calls[0][1]] == [(BOX_A, 1800), (BOX_B, 3000)]
    assert [p.parts[3] for p in made.files] == ['a', 'b', 'a']
    assert made.new == []


def test_cut_files_names_the_files_that_did_not_exist_before_the_engine_ran(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    here = CropCut(BOX_A, max_side=1800)

    async def missing(photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[CropCut]:
        return [c for c in cuts if c != here]

    monkeypatch.setattr(crops, 'missing_crop_cuts', missing)
    wants = [_want('a', BOX_A, 1800), _want('a', BOX_B, 1800), _want('a', BOX_B, 1800)]
    made = asyncio.run(crops.cut_files(wants, track_new=True))
    assert made.new == [crops.NewCut('a', CropCut(BOX_B, max_side=1800).name)]


def test_a_busy_engine_is_waited_for_by_cut_files_too(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {'n': 0}
    real = engine.__call__

    async def busy_once(photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
        calls['n'] += 1
        if calls['n'] == 1:
            raise DerivedBusyError('busy')
        return await real(photo, cuts)

    monkeypatch.setattr(crops, 'crop_store_keys', busy_once)
    made = asyncio.run(crops.cut_files([_want('a', BOX_A, 1800)]))
    assert calls['n'] == 2
    assert len(made.files) == 1
