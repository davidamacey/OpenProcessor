"""The picture file of each shot: one engine call per photo, the right box and side, a bounded retry."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from src.services.curation.derived_files import CropCut, DerivedBusyError, DerivedPhoto
from src.services.library.render import crops


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.memory_timeline import Preset

LANDSCAPE: Preset = 'landscape_1080p'
WIDE = (0.0, 0.0, 1.0, 1.0)
CROP_A = (0.1, 0.1, 0.6, 0.4)
CROP_B = (0.2, 0.15, 0.7, 0.45)


class Engine:
    """Stands for ``crop_store_keys``: records each call and names a file per cut."""

    def __init__(self, busy_first: int = 0) -> None:
        self.calls: list[tuple[str, list[CropCut]]] = []
        self.busy_first = busy_first

    async def __call__(self, photo: DerivedPhoto, cuts: Sequence[CropCut]) -> list[str]:
        self.calls.append((photo.image_id, list(cuts)))
        if len(self.calls) <= self.busy_first:
            raise DerivedBusyError('busy')
        return [f'store/{photo.image_id}/{c.name}' for c in cuts]


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Engine:
    fake = Engine()
    monkeypatch.setattr(crops, 'crop_store_keys', fake)
    monkeypatch.setattr(crops, 'served_file', lambda key: Path('/files') / key)
    monkeypatch.setattr(crops, 'RETRY_AFTER_SECONDS', 0)
    return fake


def _want(image_id: str, box: tuple[float, float, float, float]) -> crops.ShotWant:
    return crops.ShotWant(DerivedPhoto(image_id, f'/photos/{image_id}.jpg'), box)


def test_a_photo_in_two_shots_has_its_cuts_made_in_one_engine_call(engine: Engine) -> None:
    wants = [_want('a', CROP_A), _want('b', CROP_B), _want('a', CROP_B)]
    found = asyncio.run(crops.shot_files(wants, LANDSCAPE))
    assert [call[0] for call in engine.calls] == ['a', 'b']
    assert [c.box for c in engine.calls[0][1]] == [CROP_A, CROP_B]
    assert [p.parts[3] for p in found] == ['a', 'b', 'a']
    assert found[0] != found[2]


def test_every_cut_is_made_at_1_12_of_the_output_long_side(engine: Engine) -> None:
    asyncio.run(crops.shot_files([_want('a', CROP_A)], LANDSCAPE))
    [(_, [cut])] = engine.calls
    assert cut.max_side == 2151
    assert (cut.pad, cut.min_side) == (0.0, 0)


def test_a_busy_engine_is_waited_for_and_then_the_render_goes_on(engine: Engine) -> None:
    engine.busy_first = 2
    found = asyncio.run(crops.shot_files([_want('a', CROP_A)], LANDSCAPE))
    assert len(engine.calls) == 3
    assert len(found) == 1


def test_an_engine_that_stays_busy_is_given_up_after_a_bounded_number_of_tries(
    engine: Engine,
) -> None:
    engine.busy_first = 1000
    with pytest.raises(DerivedBusyError):
        asyncio.run(crops.shot_files([_want('a', CROP_A)], LANDSCAPE))
    assert len(engine.calls) == crops.BUSY_ATTEMPTS


def test_a_motion_shot_takes_the_union_of_its_rectangles_and_a_fill_shot_the_whole_frame() -> None:
    aspect = 16 / 9
    motion_from = (0.0, 0.0, 0.5, 0.5)  # 16:9 of a 16:9 photo
    motion_to = (0.25, 0.25, 0.75, 0.75)
    assert crops.shot_box(motion_from, motion_to, aspect, LANDSCAPE) == (0.0, 0.0, 0.75, 0.75)
    assert crops.shot_box(WIDE, WIDE, 4 / 3, LANDSCAPE) == WIDE
