"""format_sweep.py: the collectors read canned /analyze, photo-detail and metrics answers; compare --dry-run prints the shape."""

from __future__ import annotations

import io
import json
import re
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from PIL import Image

from scripts.research.bench3 import format_sweep as fs


if TYPE_CHECKING:
    from pathlib import Path

ANALYZE: dict[str, Any] = {
    'status': 'success',
    'image': {'width': 96, 'height': 64},
    'detections': [
        {'box': [0.1, 0.1, 0.5, 0.9], 'confidence': 0.9, 'class_id': 0, 'class_name': 'person'}
    ],
    'faces': [
        {
            'box': [0.2, 0.1, 0.3, 0.2],
            'landmarks': [0.0] * 10,
            'score': 0.9,
            'embedding': [1.0, 0.0],
        }
    ],
    'global_embedding': [0.0, 1.0],
    'ocr': {'texts': ['STOP'], 'num_texts': 1},
}


def _jpeg(width: int, height: int) -> bytes:
    out = io.BytesIO()
    Image.new('RGB', (width, height), (10, 20, 30)).save(out, 'PNG')
    return out.getvalue()


def _form_fields(request: httpx.Request) -> dict[str, str]:
    """The text fields of a multipart body (the image part has a filename and is skipped)."""
    body = request.content.decode('latin-1')
    found = re.findall(r'name="(\w+)"\r\n\r\n(.*?)\r\n--', body, flags=re.S)
    return dict(found)


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(base_url='http://stack', transport=httpx.MockTransport(handler))


def test_analyze_uses_the_cards_query_and_keeps_class_names(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen['url'] = request.url
        seen['form'] = _form_fields(request)
        return httpx.Response(200, json=ANALYZE)

    photo = tmp_path / 'scene.png'
    photo.write_bytes(_jpeg(8, 8))
    l1 = fs.analyze(_client(handler), photo)
    params = seen['url'].params
    assert json.loads(seen['form']['plan']) == {
        'branches': ['detect', 'embed_frame', 'embed_crops', 'faces', 'face_embed', 'ocr']
    }
    assert 'plan' not in params
    assert params['confidence'] == '0.25'
    assert params['face_confidence'] == '0.5'
    assert not {'include_embedding', 'include_face_embeddings', 'enable_ocr'} & set(params)
    assert seen['url'].path == '/analyze'
    assert l1['detections'] == [{'class': 'person', 'box': [0.1, 0.1, 0.5, 0.9], 'score': 0.9}]
    assert l1['ocr'] == ['STOP']
    assert l1['width'] == 96
    assert l1['ok']
    assert 'class_id' not in json.dumps(l1)


def test_a_detection_without_a_class_name_is_refused_not_guessed(tmp_path: Path) -> None:
    body = {**ANALYZE, 'detections': [{**ANALYZE['detections'][0], 'class_name': None}]}
    photo = tmp_path / 'a.png'
    photo.write_bytes(b'x')
    with pytest.raises(fs.SweepError, match='class_name'):
        fs.analyze(_client(lambda r: httpx.Response(200, json=body)), photo)


def test_a_refused_decode_is_a_record_not_an_exception(tmp_path: Path) -> None:
    photo = tmp_path / 'a.nef'
    photo.write_bytes(b'x')
    l1 = fs.analyze(_client(lambda r: httpx.Response(415, json={'detail': 'no'})), photo)
    assert l1 == {'ok': False, 'status': 415}


def test_photo_detail_gives_signals_objects_and_the_preview_file(tmp_path: Path) -> None:
    detail = {
        'width': 96,
        'height': 64,
        'signals': {'sharpness': {'value': 0.8, 'model': 'sharpness', 'version': '1'}},
        'objects': [{'class_name': 'person', 'count': 2}],
        'text': {'ocr': 'STOP\nEXIT', 'available': True},
        'faces': [{'face_id': 'f', 'box': [0, 0, 1, 1], 'person_id': None, 'name': None}],
        'preview_url': '/curation/projects/p/library/photos/i/preview',
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/library/photos/i'):
            return httpx.Response(200, json=detail)
        assert request.url.path == detail['preview_url']
        return httpx.Response(200, content=_jpeg(96, 64))

    l2 = fs.photo_level2(_client(handler), 'p', 'i', tmp_path, 'scene.jpg')
    assert l2['signals'] == {'sharpness': {'value': 0.8}}
    assert l2['objects'] == {'person': 2}
    assert l2['face_count'] == 1
    assert l2['ocr'] == ['STOP', 'EXIT']
    assert l2['preview'] == {'width': 96, 'height': 64, 'file': 'scene.jpg.preview'}
    assert (tmp_path / 'scene.jpg.preview').is_file()


METRICS = (
    '# TYPE op_frame_engine_images_total counter\n'
    'op_frame_engine_images_total{{status="ok",decode_route="cpu_raw"}} {n}\n'
    'op_frame_engine_images_total{{status="ok",decode_route="gpu"}} 40\n'
)


def test_cpu_raw_count_sums_the_decode_route_label() -> None:
    text = (
        METRICS.format(n=3)
        + 'op_frame_engine_images_total{status="err",decode_route="cpu_raw"} 2\n'
    )
    assert fs.cpu_raw_count(text) == 5


def test_full_resolution_counts_one_decode_then_none_on_the_repeat() -> None:
    state = {'decodes': 7}

    def api(request: httpx.Request) -> httpx.Response:
        assert request.url.params['max_dim'] == '8192'
        first = state.pop('first', None)
        if first is None:
            state['first'] = True
            state['decodes'] += 1
        return httpx.Response(200, content=_jpeg(300, 200))

    def engine(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=METRICS.format(n=state['decodes']))

    full = fs.full_resolution(_client(api), _client(engine), 'p', 'i')
    assert full == {'long_side': 300, 'decodes_first': 1, 'decodes_repeat': 0}


def test_dry_run_prints_the_report_shape_from_canned_answers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert fs.main(['compare', '--dry-run']) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    report = json.loads(last)
    assert report['unit'] == 'files'
    assert report['value'] == 1
    assert {'files', 'failed', 'bars', 'dropped_fields', 'rows', 'preview_cost'} <= set(
        report['raw']
    )
    assert report['raw']['failed'] == [{'file': 'canned_bad.jpg', 'bars': ['F5']}]


def test_compare_exits_1_when_a_file_fails_and_writes_the_report(tmp_path: Path) -> None:
    rows, b, c = fs.canned()
    (tmp_path / 'pictures').mkdir()
    Image.new('RGB', (96, 64), (5, 5, 5)).save(tmp_path / 'pictures' / 'canned.png')
    paths = {}
    for key, doc in (('manifest', {'files': rows}), ('b', {'records': b}), ('c', {'records': c})):
        paths[key] = tmp_path / f'{key}.json'
        paths[key].write_text(json.dumps(doc))
    out = tmp_path / 'artifacts_local' / 'r.json'
    out.parent.mkdir()
    argv = [
        'compare',
        '--manifest',
        str(paths['manifest']),
        '--b',
        str(paths['b']),
        '--c',
        str(paths['c']),
        '--b-previews',
        str(tmp_path / 'pictures'),
        '--c-previews',
        str(tmp_path / 'pictures'),
        '--out',
        str(out),
    ]
    assert fs.main(argv) == 1
    assert json.loads(out.read_text())['raw']['failed'] == [
        {'file': 'canned_bad.jpg', 'bars': ['F5']}
    ]
