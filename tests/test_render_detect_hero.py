"""``scripts/docs/render_detect_hero.py`` against a stub API: the README hero is drawn from real
``/detect`` answers, and its ``--check`` refuses boxes that are not on the objects."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image, ImageSequence

from scripts.docs import render_detect_hero as hero


# (file name, width, height, ground truth as (class name, normalised box))
IMAGES = [
    ('a.jpg', 1280, 960, [('dog', (0.20, 0.30, 0.30, 0.40))]),
    ('b.jpg', 960, 1280, [('cat', (0.50, 0.10, 0.60, 0.20)), ('chair', (0.10, 0.60, 0.20, 0.70))]),
    ('c.jpg', 800, 600, [('horse', (0.70, 0.70, 0.80, 0.80))]),
]
CATEGORIES = ['dog', 'cat', 'chair', 'horse']


@pytest.fixture(autouse=True)
def encoder(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """A stand-in for ``ffmpeg``, which a test host need not have: it records each command and
    writes the file the command names."""
    commands: list[list[str]] = []

    def run(argv: list[str], _timeout_s: float, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        commands.append(argv)
        Path(argv[-1]).write_bytes(b'webm')
        return subprocess.CompletedProcess(argv, 0, '', '')

    monkeypatch.setattr(hero, 'run_tool', run)
    return commands


def _ground_truth(path: Path) -> Path:
    images = []
    annotations: list[dict[str, Any]] = []
    for image_id, (name, width, height, objects) in enumerate(IMAGES, start=1):
        images.append({'id': image_id, 'file_name': name, 'width': width, 'height': height})
        for class_name, (x1, y1, x2, y2) in objects:
            annotations.append(
                {
                    'image_id': image_id,
                    'category_id': CATEGORIES.index(class_name),
                    # COCO boxes are [x, y, width, height] in pixels.
                    'bbox': [x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height],
                }
            )
    path.write_text(
        json.dumps(
            {
                'images': images,
                'annotations': annotations,
                'categories': [{'id': i, 'name': n} for i, n in enumerate(CATEGORIES)],
            }
        )
    )
    return path


def _originals(folder: Path, *, orientation: int | None = None) -> list[dict[str, Any]]:
    rows = []
    for name, width, height, _objects in IMAGES:
        image = Image.new('RGB', (width, height), (40, 40, 40))
        exif = Image.Exif()
        if orientation is not None:
            exif[0x0112] = orientation
        image.save(folder / name, exif=exif)
        rows.append({'file_name': name, 'license_name': 'Attribution License', 'flickr_url': 'u'})
    return rows


def _client(shift: float = 0.0, seen: list[httpx.Request] | None = None) -> httpx.Client:
    def answer(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        body = request.read()
        _name, width, height, objects = next(
            i for i in IMAGES if f'filename="{i[0]}"'.encode() in body
        )
        detections = [
            {
                'x1': x1 + shift,
                'y1': y1 + shift,
                'x2': x2 + shift,
                'y2': y2 + shift,
                'confidence': 0.91,
                'class': CATEGORIES.index(class_name),
                'class_name': class_name,
            }
            for class_name, (x1, y1, x2, y2) in objects
        ]
        return httpx.Response(
            200,
            json={
                'detections': detections,
                'num_detections': len(detections),
                'status': 'success',
                'image': {'width': width, 'height': height},
                'model': {'name': 'stub', 'backend': 'engine'},
            },
        )

    return httpx.Client(transport=httpx.MockTransport(answer))


def _render(tmp_path: Path, shift: float = 0.0) -> tuple[Path, Path]:
    originals = tmp_path / 'originals'
    originals.mkdir()
    out = tmp_path / 'out'
    with _client(shift) as client:
        hero.render(client, 'http://api.test', _originals(originals), originals, out)
    return out, _ground_truth(tmp_path / 'instances.json')


def test_a_correct_answer_is_drawn_at_the_original_pixels_and_passes(tmp_path: Path) -> None:
    out, truth = _render(tmp_path)

    record = json.loads((out / 'hero_boxes.json').read_text())
    first = record['images'][0]
    assert first['drawn'][0]['rect'] == [256, 288, 384, 384]
    assert first['answer']['detections'][0]['class_name'] == 'dog'
    frame = Image.open(out / 'a.png').convert('RGB')
    assert frame.size == (1280, 960)
    assert frame.getpixel((256, 336)) == hero.BOX_COLOR
    assert frame.getpixel((262, 336)) != hero.BOX_COLOR
    with Image.open(out / 'hero.gif') as gif:
        assert len(list(ImageSequence.Iterator(gif))) == len(IMAGES)
    assert hero.check(out, truth) == []


def test_the_landing_video_is_vp9_with_each_frame_held(
    tmp_path: Path, encoder: list[list[str]]
) -> None:
    out, _truth = _render(tmp_path)

    (argv,) = encoder
    assert argv[0] == 'ffmpeg'
    assert argv[-1] == str(out / 'hero.webm')
    assert argv[argv.index('-c:v') + 1] == 'libvpx-vp9'
    assert argv[argv.index('-t') + 1] == '7.50'


def test_a_failed_encode_stops_the_render(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(
        argv: list[str], _timeout_s: float, **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, '', 'Unknown encoder')

    monkeypatch.setattr(hero, 'run_tool', fail)

    with pytest.raises(hero.RenderError, match=r'hero\.webm.*Unknown encoder'):
        _render(tmp_path)


def test_the_request_asks_only_for_boxes_the_check_covers(tmp_path: Path) -> None:
    originals = tmp_path / 'originals'
    originals.mkdir()
    seen: list[httpx.Request] = []
    with _client(seen=seen) as client:
        hero.render(client, 'http://api.test', _originals(originals), originals, tmp_path / 'out')

    assert [r.url.path for r in seen] == ['/detect'] * len(IMAGES)
    assert {r.url.params['confidence'] for r in seen} == {str(hero.MIN_SCORE)}


def test_boxes_beside_the_objects_fail_and_are_named(tmp_path: Path) -> None:
    out, truth = _render(tmp_path, shift=0.05)

    problems = hero.check(out, truth)

    assert any(p.startswith('a.jpg: ') and 'dog' in p for p in problems), problems
    assert len(problems) >= len(IMAGES)


def test_a_drawing_made_at_the_letterbox_size_fails(tmp_path: Path) -> None:
    out, truth = _render(tmp_path)
    path = out / 'hero_boxes.json'
    record = json.loads(path.read_text())
    first = record['images'][0]
    scale = 640 / first['width']
    first['drawn'][0]['rect'] = [round(v * scale) for v in first['drawn'][0]['rect']]
    path.write_text(json.dumps(record))

    problems = hero.check(out, truth)

    assert len(problems) == 1, problems
    assert problems[0].startswith('a.jpg: ')
    assert 'dog' in problems[0]


def test_a_picture_with_no_box_at_all_fails(tmp_path: Path) -> None:
    out, truth = _render(tmp_path)
    path = out / 'hero_boxes.json'
    record = json.loads(path.read_text())
    record['images'][0]['answer']['detections'] = []
    record['images'][0]['drawn'] = []
    path.write_text(json.dumps(record))

    assert hero.check(out, truth) == ['a.jpg: no box to show']


def test_a_rotated_photo_is_refused(tmp_path: Path) -> None:
    originals = tmp_path / 'originals'
    originals.mkdir()
    rows = _originals(originals, orientation=6)

    with _client() as client, pytest.raises(hero.RenderError, match=r'a\.jpg.*orientation 6'):
        hero.render(client, 'http://api.test', rows, originals, tmp_path / 'out')


def test_check_on_the_command_line_exits_1_naming_the_box(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, truth = _render(tmp_path, shift=0.05)

    status = hero.main(['--check', str(out), '--annotations', str(truth)])

    assert status == 1
    assert 'a.jpg: dog' in capsys.readouterr().err


def test_the_six_pictures_are_public_manifest_rows() -> None:
    rows = hero.manifest_rows()

    assert [r['image_id'] for r in rows] == list(hero.IMAGE_IDS)
    assert len(rows) == 6
    assert {r['license_name'] for r in rows} == {'Attribution License'}
