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


def _small(photo: int, item: int, bbox: tuple[float, float, float, float]) -> Vehicle:
    """A vehicle of a 576 x 432 photo (the OpenALPR EU size): never long enough to cut out."""
    return Vehicle(item, photo, f'img{photo}', f'store/{photo}', bbox, 576, 432)


def _plate(score: float, box: tuple[float, float, float, float] = (0.2, 0.7, 0.5, 0.8)) -> Any:
    return RegionCandidate(
        bbox_norm=box, score=score, source='identity_text_detector', rectangularity=None
    )


def test_a_vehicle_is_cut_out_and_searched_from_the_fitted_long_side_up() -> None:
    just_over = _vehicle(1, 10, width=IDENTITY_TEXT_VEHICLE_MIN_PX, height=100)
    just_under = _vehicle(2, 20, width=IDENTITY_TEXT_VEHICLE_MIN_PX - 1, height=100)
    tall = _vehicle(3, 30, width=100, height=IDENTITY_TEXT_VEHICLE_MIN_PX)

    chosen = passes.select_vehicles([just_over, just_under, tall])

    assert sorted(chosen) == [1, 2, 3]  # every vehicle holds plates the whole photo's search finds
    assert [passes.cut_out(v) for v in (just_over, just_under, tall)] == [True, False, True]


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

    box = passes._new_box(
        passes._in_photo(_plate(0.8, (0.25, 0.5, 0.75, 0.75)), vehicle.bbox), PROFILE
    )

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
    small_plates: list[PlatePhoto] = field(default_factory=list)
    """Photos whose stored plates are all under the read floor: answered only when no floor is asked."""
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

    async def text_boxes(*_a: Any, min_height_px: float, **_k: Any) -> list[PlatePhoto]:
        return w.plates if min_height_px > 0 else w.plates + w.small_plates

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
async def test_a_photo_with_no_vehicle_settles_both_ledgers_with_no_engine_call(
    world: _World,
) -> None:
    world.vehicles = [_vehicle(1, 10, width=IDENTITY_TEXT_VEHICLE_MIN_PX - 1, height=10)]
    counts = _counts()

    await passes.find_plates(_Ctx(), PROJECT, [2, 3], PLAN, counts)  # type: ignore[arg-type]

    assert world.detector_calls == []
    assert _states(world) == {
        (k, kind, 'done', 'no_vehicle')
        for k in (2, 3)
        for kind in ('identity_text_boxes', 'identity_text_read')
    }
    assert counts['no_vehicle'] == 2


@pytest.mark.asyncio
async def test_a_plate_on_a_vehicle_too_small_to_cut_out_is_found_on_the_whole_photo(
    world: _World,
) -> None:
    """ch18 gate B3: a 576 x 432 photo's car is never 534 px long, so the vehicle search alone found 4 of 108 EU
    plates; the detector on the whole photo (letterboxed to its input, as research run R-DET measured it) finds
    the plate, stored on the vehicle it lies in."""
    small = _small(1, 10, (0.2, 0.2, 0.6, 0.6))
    assert not passes.cut_out(small)
    world.vehicles = [small]
    world.candidates = {0: [_plate(0.8, (0.3, 0.4, 0.5, 0.5))]}  # index 0: the whole photo
    counts = _counts()

    await passes.find_plates(_Ctx(), PROJECT, [1], PLAN, counts)  # type: ignore[arg-type]

    assert world.detector_calls == [[passes.WHOLE_PHOTO]]
    (item,) = world.prepared
    assert item.item_key == 10
    assert [b.bbox for b in item.boxes] == [pytest.approx((0.3, 0.4, 0.5, 0.5))]
    assert _states(world) == {(1, 'identity_text_boxes', 'done', None)}
    assert (counts['vehicles'], counts['boxes_found']) == (1, 1)


@pytest.mark.asyncio
async def test_a_plate_found_in_the_vehicle_and_on_the_whole_photo_is_stored_once(
    world: _World,
) -> None:
    big = _vehicle(1, 10, bbox=(0.2, 0.2, 0.6, 0.6))
    assert passes.cut_out(big)
    world.vehicles = [big]
    world.candidates = {
        0: [
            _plate(0.9, (0.25, 0.5, 0.75, 0.75))
        ],  # the vehicle cut: (0.3, 0.4, 0.5, 0.5) in the photo
        1: [_plate(0.7, (0.305, 0.4, 0.505, 0.5)), _plate(0.6, (0.22, 0.25, 0.3, 0.3))],
    }
    counts = _counts()

    await passes.find_plates(_Ctx(), PROJECT, [1], PLAN, counts)  # type: ignore[arg-type]

    assert world.detector_calls == [[big.bbox, passes.WHOLE_PHOTO]]
    (item,) = world.prepared
    assert [b.score for b in item.boxes] == [0.9, 0.6]  # the cut's find wins the duplicate
    assert item.boxes[0].bbox == pytest.approx((0.3, 0.4, 0.5, 0.5))
    assert counts['boxes_found'] == 2


@pytest.mark.asyncio
async def test_a_plate_in_no_vehicle_is_counted_and_not_stored(world: _World) -> None:
    """A stored plate box belongs to a vehicle item (the readings, edits and search hang on it), so a plate the
    whole photo shows outside every vehicle is counted, not stored."""
    world.vehicles = [_small(1, 10, (0.0, 0.0, 0.2, 0.2))]
    world.candidates = {0: [_plate(0.9, (0.6, 0.6, 0.8, 0.7))]}  # the whole photo
    counts = _counts()

    await passes.find_plates(_Ctx(), PROJECT, [1], PLAN, counts)  # type: ignore[arg-type]

    (item,) = world.prepared
    assert item.boxes == []
    assert (counts['outside_vehicle'], counts['boxes_found'], counts['no_plate']) == (1, 0, 1)


def test_a_plate_mostly_inside_a_vehicle_is_kept_clipped_to_it_and_goes_to_the_smallest() -> None:
    outer = _vehicle(1, 10, bbox=(0.0, 0.0, 1.0, 1.0))
    inner = _vehicle(1, 11, bbox=(0.2, 0.2, 0.6, 0.6))
    edge = _plate(0.9, (0.5, 0.5, 0.65, 0.55))  # two thirds inside ``inner``

    assert passes.holder_of(edge.bbox_norm, [outer, inner]) is inner
    assert passes.holder_of((0.55, 0.5, 0.75, 0.55), [inner]) is None  # a quarter inside
    assert passes.clipped(edge.bbox_norm, inner.bbox) == pytest.approx((0.5, 0.5, 0.6, 0.55))


def test_the_box_analyser_changes_with_the_whole_photo_search() -> None:
    assert passes.boxes_params(PROFILE)['whole_photo'] is True


@pytest.mark.asyncio
async def test_found_plates_are_stored_and_the_reading_of_that_photo_is_opened_again(
    world: _World,
) -> None:
    world.vehicles = [_vehicle(1, 10, width=1200), _vehicle(1, 11, width=800)]
    world.candidates = {0: [_plate(0.9), _plate(0.8), _plate(0.7)]}
    counts = _counts()

    await passes.find_plates(_Ctx(), PROJECT, [1], PLAN, counts)  # type: ignore[arg-type]

    assert world.detector_calls == [
        [world.vehicles[0].bbox, world.vehicles[1].bbox, passes.WHOLE_PHOTO]
    ]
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
async def test_a_photo_whose_plates_are_all_under_the_read_floor_is_counted_apart_from_no_plate(
    world: _World,
) -> None:
    world.plates = [_plate_photo(1, 10, 1)]
    world.small_plates = [_plate_photo(2, 20, 1)]
    counts = _counts()

    await passes.read_plates(_Ctx(), PROJECT, [1, 2, 3], PLAN, object(), uuid.uuid4(), counts)  # type: ignore[arg-type]

    assert world.reads_for == [10]
    assert _states(world) == {
        (1, 'identity_text_read', 'done', None),
        (2, 'identity_text_read', 'done', 'below_read_floor'),
        (3, 'identity_text_read', 'done', 'no_plate'),
    }
    assert (counts['below_read_floor'], counts['no_plate']) == (1, 1)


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
