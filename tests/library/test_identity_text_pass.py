"""The library's plate pass: which vehicles and plates it takes, what its analysers say, and what a page of
photos writes (the database statements run in ``tests/db/test_identity_text_pass_db.py``)."""

from __future__ import annotations

import dataclasses
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.library_identity_text import (
    BOXES_PER_VEHICLE,
    IDENTITY_TEXT_VEHICLE_MIN_PX,
    LIBRARY_PLATE_PROFILE,
    VEHICLES_PER_PHOTO,
)
from src.core.exceptions import EngineUnavailableError
from src.db.repos.analysers import config_sha256
from src.db.repos.library_text_box_reads import PlatePhoto, Vehicle
from src.db.repos.region_text_reread import ReadableBox, ReadableItem
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.library import identity_text_pass as passes


PROJECT = uuid.uuid4()
PROFILE = LIBRARY_PLATE_PROFILE


def _vehicle(
    photo: int, item: int, *, width: float = 1000, height: float = 800, **kw: Any
) -> Vehicle:
    """A vehicle whose box is ``width`` x ``height`` native pixels in a 4000 x 3000 photo."""
    box = (0.1, 0.1, 0.1 + width / 4000, 0.1 + height / 3000)
    return Vehicle(item, photo, f'img{photo}', f'store/{photo}', kw.get('bbox', box), 4000, 3000)


def _plate(score: float, box: tuple[float, float, float, float] = (0.2, 0.7, 0.5, 0.8)) -> Any:
    return RegionCandidate(
        bbox_norm=box, score=score, source='identity_text_detector', rectangularity=None
    )


def test_a_vehicle_is_searched_from_the_fitted_long_side_up() -> None:
    just_over = _vehicle(1, 10, width=IDENTITY_TEXT_VEHICLE_MIN_PX, height=100)
    just_under = _vehicle(2, 20, width=IDENTITY_TEXT_VEHICLE_MIN_PX - 1, height=100)
    tall = _vehicle(3, 30, width=100, height=IDENTITY_TEXT_VEHICLE_MIN_PX)

    chosen = passes.select_vehicles([just_over, just_under, tall])

    assert sorted(chosen) == [1, 3]


def test_at_most_sixteen_vehicles_of_a_photo_are_searched_largest_first() -> None:
    vehicles = [_vehicle(1, n, width=3000 - n) for n in range(VEHICLES_PER_PHOTO + 4)]

    chosen = passes.select_vehicles(vehicles)

    assert [v.item_key for v in chosen[1]] == list(range(VEHICLES_PER_PHOTO))


def test_a_vehicle_keeps_its_two_best_plates() -> None:
    kept = passes.keep_plates([_plate(0.6), _plate(0.9), _plate(0.7)])

    assert [p.score for p in kept] == [0.9, 0.7]
    assert len(kept) == BOXES_PER_VEHICLE


def test_a_found_plate_is_stored_in_the_photos_frame_as_an_accepted_machine_box() -> None:
    vehicle = _vehicle(1, 10, bbox=(0.2, 0.2, 0.6, 0.6))

    box = passes._new_box(vehicle, _plate(0.8, (0.25, 0.5, 0.75, 0.75)), PROFILE)

    assert box.bbox == pytest.approx((0.3, 0.4, 0.5, 0.5))
    assert (box.state, box.detector, box.texts) == ('accepted', 'identity_text_detector', ())


def test_the_box_analyser_changes_with_the_detector_floor_and_the_vehicle_floor_only() -> None:
    base = config_sha256(passes.boxes_params(PROFILE))
    higher = dataclasses.replace(PROFILE, confidence_floor=0.6)
    other_text_rule = dataclasses.replace(PROFILE, text_len_min=3, display_name='Other')

    assert config_sha256(passes.boxes_params(higher)) != base
    assert config_sha256(passes.boxes_params(other_text_rule)) == base


def test_the_reading_analyser_changes_with_the_reader_set_and_the_text_rules_not_the_detector() -> (
    None
):
    base = config_sha256(passes.read_params(PROFILE, line_reader_installed=True))
    without_line_reader = passes.read_params(PROFILE, line_reader_installed=False)
    newer_reader = dataclasses.replace(PROFILE, text_line_reader_version='2')
    new_rule = dataclasses.replace(PROFILE, text_len_min=3)
    other_detector = dataclasses.replace(PROFILE, confidence_floor=0.6)

    assert config_sha256(without_line_reader) != base
    assert config_sha256(passes.read_params(newer_reader, line_reader_installed=True)) != base
    assert config_sha256(passes.read_params(new_rule, line_reader_installed=True)) != base
    assert config_sha256(passes.read_params(other_detector, line_reader_installed=True)) == base


def test_a_missing_line_reader_makes_the_version_of_the_reader_irrelevant() -> None:
    newer = dataclasses.replace(PROFILE, text_line_reader_version='2')

    assert passes.read_params(PROFILE, line_reader_installed=False) == passes.read_params(
        newer, line_reader_installed=False
    )


@dataclass
class _World:
    """What the fakes of one page saw and what they answer."""

    vehicles: list[Vehicle] = field(default_factory=list)
    plates: list[PlatePhoto] = field(default_factory=list)
    candidates: dict[int, list[Any]] = field(default_factory=dict)
    detector_calls: list[list[tuple[float, ...]]] = field(default_factory=list)
    detector_error: Exception | None = None
    file_missing: bool = False
    prepared: list[Any] = field(default_factory=list)
    applied: list[Any] = field(default_factory=list)
    ledger: list[Any] = field(default_factory=list)
    forgotten: list[tuple[list[int], str]] = field(default_factory=list)
    reads_for: list[int] = field(default_factory=list)
    written: list[Any] = field(default_factory=list)


class _Ctx:
    @asynccontextmanager
    async def session(self) -> Any:
        yield object()


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    w = _World()

    async def vehicles(*_a: Any) -> list[Vehicle]:
        return w.vehicles

    async def text_boxes(*_a: Any, **_k: Any) -> list[PlatePhoto]:
        return w.plates

    async def photo(key: str) -> Any:
        return None if w.file_missing else SimpleNamespace(key=key)

    class FakeDetector:
        def __init__(self, _profile: Any) -> None:
            pass

        async def detect_batch_multi(self, _photo: Any, boxes: Any) -> list[list[Any]]:
            if w.detector_error is not None:
                raise w.detector_error
            w.detector_calls.append(list(boxes))
            return [w.candidates.get(i, []) for i, _ in enumerate(boxes)]

    async def prepare(_s: Any, items: list[Any]) -> Any:
        w.prepared.extend(items)
        return SimpleNamespace(writes=['w'], item_keys=[i.item_key for i in items])

    async def apply(_s: Any, project: uuid.UUID, **kw: Any) -> None:
        assert project == PROJECT
        w.applied.append(kw['item_keys'])

    async def fold(*_a: Any) -> object:
        return object()

    async def record(_s: Any, _p: Any, entries: list[Any]) -> int:
        w.ledger.extend(entries)
        return len(entries)

    async def forget(_s: Any, _p: Any, keys: list[int], kind: str) -> int:
        w.forgotten.append((list(keys), kind))
        return len(keys)

    async def read_item(item: ReadableItem, *_a: Any) -> list[Any]:
        w.reads_for.append(item.item_key)
        return [SimpleNamespace(box=b, rows=[], tier='confident') for b in item.boxes]

    async def write_reads(_s: Any, _p: Any, reads: list[Any], counts: dict[str, int]) -> None:
        w.written.extend(reads)
        counts['boxes_read'] += len(reads)

    for name, fake in {
        'vehicles_of_photos': vehicles,
        'text_boxes_of_photos': text_boxes,
        'photo_file_for_key': photo,
        'RegionDetector': FakeDetector,
        'prepare_region_write': prepare,
        'apply': apply,
        'fold_context': fold,
        'record_ledger': record,
        'forget_ledger': forget,
        'read_item': read_item,
        'write_reads': write_reads,
    }.items():
        monkeypatch.setattr(passes, name, fake)
    return w


PLAN = passes.Plan(PROFILE, object(), 11, 12)  # type: ignore[arg-type]


def _counts() -> dict[str, int]:
    return dict.fromkeys(
        (*passes.OWN_COUNTS, 'boxes_read', 'confident', 'partial', 'none', 'unreadable'), 0
    )


def _states(world: _World) -> set[tuple[int, str, str, str | None]]:
    return {(e.photo_key, e.kind, e.state, e.reason) for e in world.ledger}


@pytest.mark.asyncio
async def test_a_photo_with_no_large_vehicle_settles_both_ledgers_with_no_engine_call(
    world: _World,
) -> None:
    world.vehicles = [_vehicle(1, 10, width=IDENTITY_TEXT_VEHICLE_MIN_PX - 1, height=10)]
    counts = _counts()

    await passes.find_plates(_Ctx(), PROJECT, [1, 2], PLAN, counts)  # type: ignore[arg-type]

    assert world.detector_calls == []
    assert _states(world) == {
        (k, kind, 'done', 'no_vehicle')
        for k in (1, 2)
        for kind in ('identity_text_boxes', 'identity_text_read')
    }
    assert counts['no_vehicle'] == 2


@pytest.mark.asyncio
async def test_found_plates_are_stored_and_the_reading_of_that_photo_is_opened_again(
    world: _World,
) -> None:
    world.vehicles = [_vehicle(1, 10, width=1200), _vehicle(1, 11, width=800)]
    world.candidates = {0: [_plate(0.9), _plate(0.8), _plate(0.7)]}
    counts = _counts()

    await passes.find_plates(_Ctx(), PROJECT, [1], PLAN, counts)  # type: ignore[arg-type]

    assert len(world.detector_calls) == 1  # one engine call for the photo's two vehicles
    first, second = world.prepared
    assert [b.score for b in first.boxes] == [0.9, 0.8]
    assert second.boxes == []  # its stored plates, if any, are replaced by none
    assert _states(world) == {(1, 'identity_text_boxes', 'done', None)}
    assert world.forgotten == [([1], 'identity_text_read')]
    assert (counts['vehicles'], counts['boxes_found']) == (2, 2)


@pytest.mark.asyncio
async def test_a_photo_where_no_plate_was_found_settles_both_ledgers(world: _World) -> None:
    world.vehicles = [_vehicle(1, 10)]

    await passes.find_plates(_Ctx(), PROJECT, [1], PLAN, _counts())  # type: ignore[arg-type]

    assert _states(world) == {
        (1, 'identity_text_boxes', 'done', 'no_plate'),
        (1, 'identity_text_read', 'done', 'no_plate'),
    }
    assert world.forgotten == [([], 'identity_text_read')]


@pytest.mark.asyncio
async def test_a_photo_whose_file_is_gone_is_failed_so_the_next_run_asks_again(
    world: _World,
) -> None:
    world.vehicles = [_vehicle(1, 10)]
    world.file_missing = True

    await passes.find_plates(_Ctx(), PROJECT, [1], PLAN, _counts())  # type: ignore[arg-type]

    assert _states(world) == {(1, 'identity_text_boxes', 'failed', 'file_missing')}
    assert world.prepared == []


@pytest.mark.asyncio
async def test_an_engine_that_is_down_writes_nothing_and_raises(world: _World) -> None:
    world.vehicles = [_vehicle(1, 10)]
    world.detector_error = EngineUnavailableError('down')

    with pytest.raises(EngineUnavailableError):
        await passes.find_plates(_Ctx(), PROJECT, [1], PLAN, _counts())  # type: ignore[arg-type]

    assert world.ledger == []
    assert world.prepared == []
    assert world.applied == []


def _plate_photo(photo: int, item: int, n: int) -> PlatePhoto:
    boxes = tuple(ReadableBox(item, f'b{i}', 100 + i, (0.1, 0.1, 0.2, 0.2)) for i in range(n))
    return PlatePhoto(
        photo, (ReadableItem(item, f'img{photo}', f'store/{photo}', (0, 0, 1, 1), boxes),)
    )


@pytest.mark.asyncio
async def test_the_stored_plates_are_read_and_a_photo_with_none_settles_without_a_read(
    world: _World,
) -> None:
    world.plates = [_plate_photo(1, 10, 2)]
    counts = _counts()

    await passes.read_plates(_Ctx(), PROJECT, [1, 2], PLAN, object(), uuid.uuid4(), counts)  # type: ignore[arg-type]

    assert world.reads_for == [10]
    assert len(world.written) == 2
    assert _states(world) == {
        (1, 'identity_text_read', 'done', None),
        (2, 'identity_text_read', 'done', 'no_plate'),
    }
    assert (counts['boxes_asked'], counts['no_plate']) == (2, 1)


@pytest.mark.asyncio
async def test_a_reader_outage_settles_no_photo_of_the_page(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.detection.cascade_detect.ocr_recognizer import OcrUnavailableError

    async def down(*_a: Any) -> list[Any]:
        raise OcrUnavailableError('engine down')

    world.plates = [_plate_photo(1, 10, 1)]
    monkeypatch.setattr(passes, 'read_item', down)

    with pytest.raises(OcrUnavailableError):
        await passes.read_plates(_Ctx(), PROJECT, [1], PLAN, object(), uuid.uuid4(), _counts())  # type: ignore[arg-type]

    assert world.ledger == []
    assert world.written == []
