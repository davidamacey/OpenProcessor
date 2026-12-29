"""The page rule: full-width strips that overlap, and every line once, whole, in order."""

from __future__ import annotations

import io

import pytest
from openprocessor_vision import pb
from openprocessor_vision.pages import Strip, cut, join
from PIL import Image


def _jpeg_size(strip: Strip) -> tuple[int, int]:
    with Image.open(io.BytesIO(strip.content)) as image:
        assert image.format == 'JPEG'
        return image.size


@pytest.mark.parametrize(
    ('size', 'want'),
    [
        ((1920, 1080), [(0, 1080)]),
        ((1400, 1920), [(0, 1920)]),
        ((2480, 3508), [(0, 2480), (2288, 1220)]),
        ((500, 2000), [(0, 640), (448, 640), (896, 640), (1344, 640), (1792, 208)]),
        ((4000, 1000), [(0, 1000)]),
    ],
    ids=['short', 'at-the-limit', 'a4', 'narrow', 'wide'],
)
def test_the_strips_of_a_page(size: tuple[int, int], want: list[tuple[int, int]]) -> None:
    strips = cut(Image.new('L', size, 'white'))
    assert [(s.top, s.height) for s in strips] == want
    assert [_jpeg_size(s) for s in strips] == [(size[0], height) for _, height in want]
    assert {s.page_height for s in strips} == {size[1]}


def test_the_orientation_tag_is_applied_before_the_cut() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # stored lying, shown upright
    stored = io.BytesIO()
    Image.new('RGB', (3000, 2000), 'white').save(stored, 'JPEG', exif=exif)
    with Image.open(stored) as image:
        strips = cut(image)
    assert [_jpeg_size(s) for s in strips] == [(2000, 2000), (2000, 1192)]
    assert strips[0].page_height == 3000


def test_a_transparent_page_is_read_on_white() -> None:
    page = Image.new('RGBA', (100, 100), (0, 0, 0, 0))
    with Image.open(io.BytesIO(cut(page)[0].content)) as image:
        assert image.getpixel((50, 50)) == (255, 255, 255)


# A page of 1000 by 1000 cut into two strips of 600 that overlap by 200.
STRIPS = [Strip(b'', 0, 600, 1000), Strip(b'', 400, 600, 1000)]


def _line(text: str, strip: Strip, top: float, bottom: float, score: float = 0.9) -> pb.TextLine:
    """A line at page pixels ``top`` to ``bottom`` as the engine answers it for ``strip``: in the
    strip's own coordinates, cut at its edges."""
    y1 = max(top - strip.top, 0) / strip.height
    y2 = min(bottom - strip.top, strip.height) / strip.height
    return pb.TextLine(
        text=text,
        score=score,
        quad=pb.Quad(
            top_left=pb.Point(x=0.1, y=y1),
            top_right=pb.Point(x=0.5, y=y1),
            bottom_right=pb.Point(x=0.5, y=y2),
            bottom_left=pb.Point(x=0.1, y=y2),
        ),
    )


def _page(*lines: pb.TextLine) -> pb.TextPage:
    return pb.TextPage(
        status=pb.ItemStatus(state=pb.ITEM_STATE_OK), result=pb.TextResult(lines=lines)
    )


def test_a_line_in_the_overlap_comes_once_with_the_higher_score() -> None:
    first, second = STRIPS
    lines = join(
        STRIPS,
        [
            _page(_line('worse', first, 480, 500, 0.4), _line('kept', first, 520, 540, 0.9)),
            _page(_line('better', second, 481, 501, 0.8), _line('dropped', second, 520, 540, 0.7)),
        ],
    )
    assert [line.text for line in lines] == ['kept', 'better']


def test_a_cut_line_comes_whole() -> None:
    first, second = STRIPS
    # 580 to 680 crosses the lower edge of the first strip: only 20 pixels of it are there
    lines = join(
        STRIPS,
        [
            _page(_line('half', first, 580, 680, 0.99)),
            _page(_line('whole', second, 580, 680, 0.5)),
        ],
    )
    assert [line.text for line in lines] == ['whole']
    # and 330 to 430 crosses the upper edge of the second
    lines = join(
        STRIPS,
        [_page(_line('whole', first, 330, 430)), _page(_line('half', second, 330, 430, 0.99))],
    )
    assert [line.text for line in lines] == ['whole']


def test_the_pages_own_edges_cut_nothing() -> None:
    first, second = STRIPS
    lines = join(
        STRIPS,
        [_page(_line('at-the-top', first, 0, 20)), _page(_line('at-the-foot', second, 980, 1000))],
    )
    assert [line.text for line in lines] == ['at-the-top', 'at-the-foot']


def test_lines_are_in_page_coordinates_strips_first_then_the_engines_order() -> None:
    first, second = STRIPS
    lines = join(
        STRIPS,
        [
            _page(_line('b', first, 200, 220), _line('a', first, 100, 120)),
            _page(_line('d', second, 900, 920), _line('c', second, 700, 720)),
        ],
    )
    assert [line.text for line in lines] == ['b', 'a', 'd', 'c']
    tops = [round(line.quad.top_left.y * 1000) for line in lines]
    assert tops == [200, 100, 900, 700]
    assert [round(line.quad.bottom_right.y * 1000) for line in lines] == [220, 120, 920, 720]
    assert lines[0].quad.top_left.x == pytest.approx(0.1)


def test_side_by_side_lines_are_two_lines() -> None:
    first, second = STRIPS
    right = _line('right', second, 480, 500)
    for corner in (right.quad.top_left, right.quad.bottom_left):
        corner.x = 0.6
    for corner in (right.quad.top_right, right.quad.bottom_right):
        corner.x = 0.9
    lines = join(STRIPS, [_page(_line('left', first, 480, 500)), _page(right)])
    assert [line.text for line in lines] == ['left', 'right']


def test_a_page_with_a_strip_missing_is_not_joined() -> None:
    failed = pb.TextPage(status=pb.ItemStatus(state=pb.ITEM_STATE_FAILED, reason='MEMORY_BUDGET'))
    with pytest.raises(ValueError, match='MEMORY_BUDGET'):
        join(STRIPS, [_page(), failed])
    with pytest.raises(ValueError, match='zip'):
        join(STRIPS, [_page()])
