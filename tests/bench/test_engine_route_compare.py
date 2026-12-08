"""engine_route_compare: record writes one file per route; compare judges a fake API's answers."""

from __future__ import annotations

import json
import re
import zlib
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import pytest

from scripts.bench import engine_route_compare as erc


if TYPE_CHECKING:
    from pathlib import Path

N_PHOTOS = 16
DETECTOR = 'yolov11_small_trt_end2end'
BIG_SLACK = 1000.0  # the fake answers in microseconds; latency has its own test


class FakeApi:
    """An API whose answers depend only on the request's route and content, plus knobs."""

    def __init__(self) -> None:
        self.cosine = 1.0
        self.extra_field = False
        self.calls = 0

    def _vector(self, seed: int) -> list[float]:
        rng = np.random.default_rng(seed)
        v = rng.normal(size=64)
        if self.cosine < 1.0:
            other = rng.normal(size=64)
            other -= v * (other @ v) / (v @ v)
            other *= np.linalg.norm(v) / np.linalg.norm(other)
            t = float(np.sqrt(1 - self.cosine**2) / self.cosine)
            v = v + t * other
        return [float(x) for x in v]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        content = request.content
        names = re.findall(rb'filename="([^"]+)"', content)
        key = b'|'.join([request.url.raw_path, *names]) + (b'' if names else content)
        seed = zlib.crc32(key)
        answer: dict[str, Any] = {
            'status': 'success',
            'embedding': self._vector(seed),
            'score': 0.5,
            'total_time_ms': float(self.calls),
        }
        if self.extra_field:
            answer['encoder'] = 'x'
        return httpx.Response(200, json=answer)


@pytest.fixture
def photos(tmp_path: Path) -> list[Path]:
    folder = tmp_path / 'photos'
    folder.mkdir()
    for i in range(N_PHOTOS):
        (folder / f'p{i:02d}.jpg').write_bytes(b'jpeg' + bytes([i]))
    return erc.select_photos(folder, N_PHOTOS)


def _client(api: FakeApi) -> httpx.Client:
    return httpx.Client(base_url='http://fake', transport=httpx.MockTransport(api.handle))


def test_record_writes_one_file_per_route_with_vectors(tmp_path: Path, photos: list[Path]) -> None:
    out = tmp_path / 'rec'
    counts = erc.record(_client(FakeApi()), photos, out, DETECTOR)
    names = {r.name for r in erc.routes(DETECTOR)}
    assert {p.stem for p in out.glob('*.json')} == names
    assert counts['detect'] == N_PHOTOS
    assert counts['embed_batch'] == N_PHOTOS // erc.CHUNK
    assert counts['embed_text'] == len(erc.TEXTS)
    doc = json.loads((out / 'embed_image.json').read_text())
    assert len(doc['requests'][0]['answer']['embedding']) == 64
    assert doc['median_ms'] > 0


def test_compare_passes_on_equal_answers(tmp_path: Path, photos: list[Path]) -> None:
    out = tmp_path / 'rec'
    erc.record(_client(FakeApi()), photos, out, DETECTOR)
    verdicts = erc.compare(_client(FakeApi()), photos, out, DETECTOR, latency_slack=BIG_SLACK)
    assert {n: p for n, p in verdicts.items() if p} == {}


def test_compare_fails_on_a_vector_at_cosine_099(tmp_path: Path, photos: list[Path]) -> None:
    out = tmp_path / 'rec'
    erc.record(_client(FakeApi()), photos, out, DETECTOR)
    drifted = FakeApi()
    drifted.cosine = 0.99
    verdicts = erc.compare(_client(drifted), photos, out, DETECTOR, latency_slack=BIG_SLACK)
    assert any('lowest vector cosine' in p for p in verdicts['embed_image'])
    assert any('median vector cosine' in p for p in verdicts['embed_image'])
    assert not any('field difference' in p for p in verdicts['embed_image'])


def test_compare_passes_a_vector_at_cosine_0999(tmp_path: Path, photos: list[Path]) -> None:
    out = tmp_path / 'rec'
    erc.record(_client(FakeApi()), photos, out, DETECTOR)
    near = FakeApi()
    near.cosine = 0.9995
    verdicts = erc.compare(_client(near), photos, out, DETECTOR, latency_slack=BIG_SLACK)
    assert verdicts['embed_image'] == []


def test_compare_fails_on_a_field_that_differs(tmp_path: Path, photos: list[Path]) -> None:
    out = tmp_path / 'rec'
    erc.record(_client(FakeApi()), photos, out, DETECTOR)
    changed = FakeApi()
    changed.extra_field = True
    verdicts = erc.compare(_client(changed), photos, out, DETECTOR, latency_slack=BIG_SLACK)
    assert any('only in the new answer' in p for p in verdicts['detect'])


def test_compare_refuses_recordings_of_other_photos(tmp_path: Path, photos: list[Path]) -> None:
    out = tmp_path / 'rec'
    erc.record(_client(FakeApi()), photos, out, DETECTOR)
    verdicts = erc.compare(_client(FakeApi()), photos[:8], out, DETECTOR, latency_slack=BIG_SLACK)
    assert any('record again' in p for p in verdicts['detect'])


def test_a_status_change_is_a_difference(tmp_path: Path, photos: list[Path]) -> None:
    out = tmp_path / 'rec'
    erc.record(_client(FakeApi()), photos, out, DETECTOR)
    down = httpx.Client(
        base_url='http://fake',
        transport=httpx.MockTransport(lambda _r: httpx.Response(503, json={'detail': 'busy'})),
    )
    verdicts = erc.compare(down, photos, out, DETECTOR, latency_slack=BIG_SLACK)
    assert any('status 200 became 503' in p for p in verdicts['detect'])


def test_latency_above_the_recorded_median_fails() -> None:
    slow = erc.RouteResult('detect', [], [], recorded_ms=10.0, new_ms=10.5)
    assert erc.judge(slow, 1.0) == ['median latency 10.5 ms is above the recorded 10.0 ms']
    assert erc.judge(slow, 1.1) == []
    assert erc.judge(erc.RouteResult('detect', [], [], 10.0, 9.9), 1.0) == []


def test_diff_skips_timing_fields_and_compares_plain_numbers_exactly() -> None:
    out = erc.Diffs()
    erc.diff(
        {'total_time_ms': 1, 'score': 0.5}, {'total_time_ms': 9, 'score': 0.5001}, 'a', out, 0.0
    )
    assert out.fields == ['a.score: 0.5 became 0.5001']
    out = erc.Diffs()
    erc.diff({'score': 0.5}, {'score': 0.5001}, 'a', out, 0.001)
    assert out.fields == []


def test_the_model_test_route_is_asked_by_the_served_model_name() -> None:
    """``/models/{name}/test`` takes the served name; the route adds ``_trt_end2end`` itself."""
    args = erc._parser().parse_args(['record', '--photos', '/p', '--out', '/o'])
    assert args.detector_model == 'yolov11_small'


def _diff_fields(old: Any, new: Any) -> list[str]:
    out = erc.Diffs()
    erc.diff(old, new, 'a', out, 0.0)
    return out.fields


def test_answers_that_differ_only_in_request_id_and_time_are_equal() -> None:
    old = {'request_id': 'aaa', 'total_time_ms': 1.0, 'boxes': [{'x1': 0.1}]}
    new = {'request_id': 'bbb', 'total_time_ms': 9.0, 'boxes': [{'x1': 0.1}]}
    assert _diff_fields(old, new) == []


def test_a_box_that_differs_is_still_a_difference() -> None:
    old = {'request_id': 'aaa', 'boxes': [{'x1': 0.1}]}
    new = {'request_id': 'bbb', 'boxes': [{'x1': 0.2}]}
    assert _diff_fields(old, new) == ['a.boxes[0].x1: 0.1 became 0.2']


def _det(x1: float, y1: float, x2: float, y2: float, name: str) -> dict[str, Any]:
    return {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'class_name': name}


def test_detections_in_another_order_match_by_overlap() -> None:
    car, dog = _det(0.1, 0.1, 0.4, 0.4, 'car'), _det(0.5, 0.5, 0.9, 0.9, 'dog')
    assert _diff_fields({'detections': [car, dog]}, {'detections': [dog, car]}) == []


def test_a_moved_detection_is_reported_against_its_overlapping_partner() -> None:
    car, dog = _det(0.1, 0.1, 0.4, 0.4, 'car'), _det(0.5, 0.5, 0.9, 0.9, 'dog')
    moved = _det(0.1, 0.1, 0.4, 0.45, 'car')
    assert _diff_fields({'detections': [car, dog]}, {'detections': [dog, moved]}) == [
        'a.detections[0].y2: 0.4 became 0.45'
    ]


def test_listed_boxes_of_a_box_field_match_by_overlap() -> None:
    a, b = {'box': [0.1, 0.1, 0.4, 0.4]}, {'box': [0.5, 0.5, 0.9, 0.9]}
    assert _diff_fields([a, b], [b, a]) == []
