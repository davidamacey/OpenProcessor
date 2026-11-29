"""Face regions of a file: the stored-to-displayed map for the eight orientations (held to the
engine's own pixel arithmetic), the AppliedToDimensions rule, the match and the export."""

from __future__ import annotations

import pytest

from src.domain.capture_regions import parse_regions
from src.domain.face_regions import (
    MATCH_IOU,
    RegionBox,
    export_regions,
    match_regions,
    place_regions,
    region_box,
    stored_size,
    to_displayed,
    to_stored,
)


STORED_W, STORED_H = 8, 6
CELLS = [(x, y) for x in range(1, 4) for y in range(2, 4)]  # stored columns 1..3, rows 2..3


def engine_orient(cells: list[tuple[int, int]], w: int, h: int, frame: int) -> tuple[set, int, int]:
    """The cells after ``native/frame_engine/src/kernels.rs`` ``orient_source`` (a transpose for 5 to
    8, then a horizontal flip for 2, 3, 6, 7, then a vertical flip for 3, 4, 7, 8), found by asking
    each output pixel where it comes from, exactly as the kernel does."""
    out_w, out_h = (h, w) if frame in (5, 6, 7, 8) else (w, h)
    marked = set(cells)
    found = set()
    for y in range(out_h):
        for x in range(out_w):
            xx, yy = x, y
            if frame in (3, 4, 7, 8):
                yy = out_h - 1 - yy
            if frame in (2, 3, 6, 7):
                xx = out_w - 1 - xx
            source = (yy, xx) if frame in (5, 6, 7, 8) else (xx, yy)
            if source in marked:
                found.add((x, y))
    return found, out_w, out_h


def stored_region() -> dict[str, object]:
    return {
        'name': 'Alice',
        'x': 2.5 / STORED_W,
        'y': 3.0 / STORED_H,
        'w': 3 / STORED_W,
        'h': 2 / STORED_H,
        'applied_w': STORED_W,
        'applied_h': STORED_H,
    }


@pytest.mark.parametrize('frame', range(1, 9))
def test_a_stored_region_lands_where_the_engine_puts_its_pixels(frame: int) -> None:
    cells, out_w, out_h = engine_orient(CELLS, STORED_W, STORED_H, frame)
    expected = (
        min(x for x, _ in cells) / out_w,
        min(y for _, y in cells) / out_h,
        (max(x for x, _ in cells) + 1) / out_w,
        (max(y for _, y in cells) + 1) / out_h,
    )
    box = region_box(stored_region(), width=out_w, height=out_h, frame=frame)
    assert box is not None
    assert box.bbox == pytest.approx(expected)


@pytest.mark.parametrize('frame', range(1, 9))
def test_displayed_and_stored_are_inverse(frame: int) -> None:
    back = to_stored(*to_displayed(0.3, 0.6, 0.1, 0.2, frame), frame)
    assert back == pytest.approx((0.3, 0.6, 0.1, 0.2))


def test_the_size_of_the_dimensions_decides_the_space_the_area_is_in() -> None:
    # a photo stored 8x6 and displayed 6x8 (frame 6)
    spec = {**stored_region()}
    shown = region_box(spec, width=6, height=8, frame=6)
    assert shown is not None
    assert shown.bbox != pytest.approx((0.0, 0.0, 1.0, 1.0))
    # a Lightroom-style file: dimensions are the displayed size, the area is already displayed
    lightroom = {**spec, 'applied_w': 6, 'applied_h': 8}
    kept = region_box(lightroom, width=6, height=8, frame=6)
    assert kept is not None
    x, y, w, h = (float(lightroom[k]) for k in ('x', 'y', 'w', 'h'))  # type: ignore[arg-type]
    assert kept.bbox == pytest.approx((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    # any other size: refused, never placed
    for bad in ((4000, 3000), (8, 8), (0, 0)):
        stale = {**spec, 'applied_w': bad[0], 'applied_h': bad[1]}
        assert region_box(stale, width=6, height=8, frame=6) is None


def test_transposed_dimensions_without_a_turned_orientation_are_refused() -> None:
    transposed = {**stored_region(), 'applied_w': STORED_H, 'applied_h': STORED_W}
    assert region_box(transposed, width=STORED_W, height=STORED_H, frame=1) is None
    assert region_box(transposed, width=STORED_W, height=STORED_H, frame=3) is None


def test_a_region_with_no_dimensions_is_placed_only_where_no_orientation_applies() -> None:
    bare = {**stored_region(), 'applied_w': None, 'applied_h': None}
    assert region_box(bare, width=STORED_W, height=STORED_H, frame=1) is not None
    assert region_box(bare, width=STORED_H, height=STORED_W, frame=6) is None
    assert region_box(bare, width=STORED_W, height=STORED_H, frame=3) is None


def test_refused_regions_are_counted_apart() -> None:
    stale = {**stored_region(), 'applied_w': 1, 'applied_h': 1}
    placed = place_regions([stored_region(), stale], width=STORED_W, height=STORED_H, frame=1)
    assert [b.name for b in placed.boxes] == ['Alice']
    assert placed.refused == 1


def box(x1: float, y1: float, x2: float, y2: float, name: str = 'n') -> RegionBox:
    return RegionBox(name, (x1, y1, x2, y2))


def test_a_region_takes_the_face_it_overlaps_best_and_a_face_takes_one_region() -> None:
    faces = [(0.0, 0.0, 0.2, 0.2), (0.5, 0.5, 0.7, 0.7)]
    got = match_regions([box(0.01, 0.0, 0.21, 0.2, 'a'), box(0.52, 0.5, 0.72, 0.7, 'b')], faces)
    assert [m.face_index for m in got] == [0, 1]
    twin = match_regions([box(0.0, 0.0, 0.2, 0.2, 'a'), box(0.02, 0.0, 0.22, 0.2, 'b')], faces[:1])
    assert [m.face_index for m in twin] == [0, None]


def test_below_the_overlap_bar_a_region_is_a_face_of_its_own() -> None:
    assert MATCH_IOU == 0.3
    faces = [(0.0, 0.0, 0.2, 0.2)]
    far = match_regions([box(0.15, 0.0, 0.35, 0.2)], faces)  # iou 0.05/0.35
    assert far[0].face_index is None
    near = match_regions([box(0.07, 0.0, 0.27, 0.2)], faces)  # iou 0.13/0.27 above 0.3
    assert near[0].face_index == 0


@pytest.mark.parametrize('frame', range(1, 9))
def test_what_is_written_reads_back_as_the_same_boxes(frame: int) -> None:
    width, height = (6, 8) if frame in (5, 6, 7, 8) else (8, 6)
    faces = [('Alice', (0.1, 0.2, 0.3, 0.5)), ('Bob', (0.6, 0.1, 0.9, 0.4))]
    info = export_regions(faces, width=width, height=height, frame=frame)
    assert info is not None
    assert info['AppliedToDimensions'] == {
        'W': stored_size(width, height, frame)[0],
        'H': stored_size(width, height, frame)[1],
        'Unit': 'pixel',
    }
    read = parse_regions({'XMP-mwg-rs:RegionInfo': info})
    placed = place_regions(read, width=width, height=height, frame=frame)
    assert placed.refused == 0
    assert [b.name for b in placed.boxes] == [n for n, _ in faces]
    for got, (_name, want) in zip(placed.boxes, faces, strict=True):
        assert got.bbox == pytest.approx(want)


def test_nothing_named_writes_nothing() -> None:
    assert export_regions([], width=8, height=6, frame=1) is None


def test_an_unnamed_neighbour_does_not_shift_a_name_to_the_wrong_area() -> None:
    def item(name: str | None, kind: str, x: float) -> dict[str, object]:
        out: dict[str, object] = {
            'Area': {'X': x, 'Y': 0.3, 'W': 0.1, 'H': 0.2, 'Unit': 'normalized'},
            'Type': kind,
        }
        if name:
            out['Name'] = name
        return out

    info = {
        'AppliedToDimensions': {'W': 4000, 'H': 3000, 'Unit': 'pixel'},
        'RegionList': [
            item('Alice', 'Face', 0.25),
            item(None, 'Pet', 0.5),
            item('Bob', 'Face', 0.75),
        ],
    }
    got = parse_regions({'XMP-mwg-rs:RegionInfo': info})
    assert [(r['name'], r['x']) for r in got] == [('Alice', 0.25), ('Bob', 0.75)]


def test_the_structure_syntax_escapes_every_character_exiftool_reads_as_syntax() -> None:
    from src.domain.sidecar_tags import structure_value

    name = 'a, b] c} d| e{ [f'
    assert structure_value({'Name': name}) == '{Name=a|, b|] c|} d|| e|{ |[f}'
    nested = {'Area': {'X': 0.25}, 'RegionList': [{'Name': 'A'}, {'Name': 'B'}]}
    assert structure_value(nested) == '{Area={X=0.250000},RegionList=[{Name=A},{Name=B}]}'


def _sidecar(region_info: dict[str, object] | None = None) -> dict[str, list[str]]:
    from src.domain.sidecar_tags import sidecar_tags

    return sidecar_tags(
        taken_local=None,
        taken_utc=None,
        lat=None,
        lon=None,
        altitude_m=None,
        title=None,
        caption=None,
        keyword_paths=(),
        location_policy='store',
        origin='lib',
        region_info=region_info,
    )


def test_a_sidecar_with_regions_carries_the_structure_under_the_mwg_tag() -> None:
    from src.domain.sidecar_tags import REGION_TAG

    info = export_regions([('Ann, B', (0.1, 0.2, 0.3, 0.5))], width=8, height=6, frame=1)
    assert _sidecar() == {}
    tags = _sidecar(info)
    assert tags[REGION_TAG][0].startswith(
        '{AppliedToDimensions={W=8,H=6,Unit=pixel},RegionList=[{Area='
    )
    assert 'Name=Ann|, B' in tags[REGION_TAG][0]
    assert 'XMP-xmp:CreatorTool' in tags
