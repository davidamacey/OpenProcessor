"""The offline half of ``tests/live/test_vision_*.py``: each comparison those card tests rely on fails on the
fault it is there for, the made page is what it says it is, and the metrics of the engine are read right.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from openprocessor_vision import VisionClient, pages, pb
from PIL import Image, ImageDraw, ImageFont

from tests._fake_args import fake_as
from tests.live import _vision_engine, _vision_page, test_vision_route_parity
from tests.live._vision_compare import assert_near, assert_same_vector, cosine, order_errors


PAGE_W, PAGE_H = _vision_page.PAGE


def _boxes_of_the_lines() -> list[tuple[str, float, float, float, float]]:
    """``(text, x1, y1, x2, y2)`` in page pixels of every line as it is drawn."""
    draw = ImageDraw.Draw(Image.new('RGB', _vision_page.PAGE))
    font = ImageFont.load_default(size=_vision_page.FONT_PX)
    return [
        (text, *draw.textbbox((_vision_page.MARGIN, top), text, font=font))
        for top, text in _vision_page.lines_of_the_page()
    ]


def _line(text: str, x1: float, y1: float, x2: float, y2: float) -> pb.TextLine:
    quad = pb.Quad(
        top_left=pb.Point(x=x1, y=y1),
        top_right=pb.Point(x=x2, y=y1),
        bottom_right=pb.Point(x=x2, y=y2),
        bottom_left=pb.Point(x=x1, y=y2),
    )
    return pb.TextLine(quad=quad, text=text, score=0.95, detector_score=0.9)


def _read_perfectly(strips: list[pages.Strip]) -> list[pb.TextPage]:
    """What a reader with no error answers for each strip: every line that shows in it, cut at its edges."""
    answers = []
    for strip in strips:
        result = pb.TextResult()
        for text, x1, y1, x2, y2 in _boxes_of_the_lines():
            top, bottom = max(y1 - strip.top, 0.0), min(y2 - strip.top, strip.height)
            if bottom <= top:
                continue
            seen = text if bottom - top > (y2 - y1) - 1 else text[: len(text) // 2]
            result.lines.append(
                _line(seen, x1 / PAGE_W, top / strip.height, x2 / PAGE_W, bottom / strip.height)
            )
        answers.append(pb.TextPage(status=pb.ItemStatus(state=pb.ITEM_STATE_OK), result=result))
    return answers


def test_the_page_is_a4_at_300_dots_with_distinct_lines_that_fit() -> None:
    assert (round(210 / 25.4 * 300), round(297 / 25.4 * 300)) == _vision_page.PAGE
    image, lines = _vision_page.sheet()
    assert image.size == _vision_page.PAGE
    assert len(lines) > 40
    assert len({line.text for line in lines}) == len(lines)
    for text, x1, y1, x2, y2 in _boxes_of_the_lines():
        assert 0 <= x1 < x2 <= PAGE_W - 100, text
        assert 0 <= y1 < y2 <= PAGE_H - 100, text
    # ink where the lines are said to be
    for line in lines:
        middle = round(line.middle * PAGE_H)
        band = image.crop((0, middle - 12, PAGE_W, middle + 12)).convert('L')
        assert np.asarray(band).min() < 60, line.text


def test_the_page_is_cut_so_that_lines_fall_in_the_overlap_and_across_an_edge() -> None:
    strips = pages.cut(_vision_page.sheet()[0])
    assert len(strips) == 2
    first, second = strips
    overlap = (second.top, first.top + first.height)
    spans = [(y1, y2) for _, _, y1, _, y2 in _boxes_of_the_lines()]
    assert any(overlap[0] < y1 and y2 < overlap[1] for y1, y2 in spans), 'no line read twice'
    assert any(y1 < edge < y2 for y1, y2 in spans for edge in overlap), 'no line across an edge'


@pytest.fixture(scope='module')
def read() -> tuple[list[_vision_page.Line], list[pb.TextLine]]:
    image, expected = _vision_page.sheet()
    strips = pages.cut(image)
    return expected, pages.join(strips, _read_perfectly(strips))


def test_a_page_read_without_error_has_each_line_once(read: Any) -> None:
    expected, joined = read
    assert _vision_page.compare(expected, joined) == _vision_page.Reading([], [], [])


def test_a_lost_line_is_reported(read: Any) -> None:
    expected, joined = read
    found = _vision_page.compare(expected, joined[:7] + joined[8:])
    assert found == _vision_page.Reading(lost=[expected[7].text], doubled=[], extra=[])


def test_a_doubled_line_is_reported(read: Any) -> None:
    expected, joined = read
    found = _vision_page.compare(expected, [*joined, joined[31]])
    assert found == _vision_page.Reading(lost=[], doubled=[expected[31].text], extra=[])


def test_a_line_read_wrongly_or_in_the_wrong_place_is_lost_and_extra(read: Any) -> None:
    expected, joined = read
    wrong = pb.TextLine()
    wrong.CopyFrom(joined[3])
    wrong.text = 'something else entirely'
    found = _vision_page.compare(expected, [*joined[:3], wrong, *joined[4:]])
    assert found == _vision_page.Reading([expected[3].text], [], ['something else entirely'])
    moved = [replace(expected[0], middle=expected[5].middle), *expected[1:]]
    assert _vision_page.compare(moved, joined).lost == [expected[0].text]


def test_a_small_slip_of_the_reader_is_still_the_line(read: Any) -> None:
    expected, joined = read
    slip = pb.TextLine()
    slip.CopyFrom(joined[2])
    slip.text = slip.text.replace(' ', '', 1).upper()[:-1]
    found = _vision_page.compare(expected, [*joined[:2], slip, *joined[3:]])
    assert found == _vision_page.Reading([], [], [])


def _vectors(count: int) -> list[list[float]]:
    """Crop vectors of ``count`` objects: each near its own direction, all of one family."""
    return [[1.0] * 16 + [8.0 if at == own else 0.0 for at in range(count)] for own in range(count)]


def test_crop_vectors_in_their_order_pass() -> None:
    want = _vectors(5)
    assert order_errors([list(v) for v in want], want) == []


def test_a_crop_order_shifted_by_one_fails() -> None:
    want = _vectors(5)
    errors = order_errors(want[1:] + want[:1], want)
    assert any('vector 0 is nearer to box 1' in e for e in errors), errors
    assert order_errors(want[:4], want) == ['4 vectors for 5 boxes']


def test_two_swapped_vectors_that_look_alike_still_fail() -> None:
    """Two near-identical objects pass the cosine floor; the nearest-own rule still sees the swap."""
    want = [[1.0, 0.0, 0.0], [1.0, 0.04, 0.0], [0.0, 1.0, 0.0]]
    assert cosine(want[0], want[1]) > 0.999
    errors = order_errors([want[1], want[0], want[2]], want)
    assert len(errors) == 2, errors


def test_a_vector_off_by_more_than_the_tolerance_fails() -> None:
    want = [1.0, 0.0, 0.0]
    assert_same_vector('within', [1.0, 0.01, 0.0], want)
    with pytest.raises(AssertionError, match=r'cosine 0\.9998'):
        assert_same_vector('off', [1.0, 0.02, 0.0], want)
    assert order_errors([[1.0, 0.1, 0.0]], [want]) != []
    with pytest.raises(ValueError, match='not of one space'):
        cosine([1.0], want)


def test_a_value_off_by_more_than_the_tolerance_fails() -> None:
    assert_near('within', [0.50005], [0.5])
    with pytest.raises(AssertionError, match=r'against 0\.5'):
        assert_near('off', [0.5002], [0.5])
    with pytest.raises(AssertionError, match='1 values against 2'):
        assert_near('short', [0.5], [0.5, 0.5])


METRICS = """\
# TYPE op_frame_engine_in_flight gauge
op_frame_engine_in_flight 2
op_frame_engine_model_device_bytes{model="yolo26_small_pose"} 100
op_frame_engine_model_device_bytes{model="yolo26_small_trt"} 7
op_frame_engine_model_device_bytes_peak{model="yolo26_small_pose"} 5000
"""


def test_a_gauge_is_the_sum_of_its_own_series(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = SimpleNamespace(text=METRICS)
    answer.raise_for_status = lambda: answer
    monkeypatch.setattr(_vision_engine.httpx, 'get', lambda *_a, **_kw: answer)
    engine = _vision_engine.Engine(
        '127.0.0.1:1', 'http://127.0.0.1:2/metrics', fake_as(VisionClient, None)
    )
    assert engine.gauges('op_frame_engine_in_flight') == 2
    assert engine.gauges('op_frame_engine_model_device_bytes') == 107
    assert engine.gauges('op_frame_engine_model_device_bytes', model='yolo26_small_pose') == 100


@pytest.mark.parametrize('variable', ['OP_TEST_PHOTO_DIR', 'OP_TEST_FACE_IMAGES'])
def test_a_missing_photo_folder_fails_by_name(
    variable: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.delenv(variable, raising=False)
    with pytest.raises(pytest.fail.Exception, match=variable):
        _vision_engine.photos(variable, 3)
    monkeypatch.setenv(variable, str(tmp_path))
    with pytest.raises(pytest.fail.Exception, match=r'no \.jpg photo'):
        _vision_engine.photos(variable, 3)


def test_the_tensor_plan_of_the_detect_row_is_one_the_engine_client_accepts() -> None:
    plan = test_vision_route_parity.tensor_detect_plan()
    assert plan.branches == ('detect',)
    assert plan.detector.model == 'yolo26_small_trt'
