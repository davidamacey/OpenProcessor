"""pose_precision_compare: COCO key-point AP of answers captured through the engine, FP32 against FP16.

The annotations are two small made-up photos in the COCO person key-point form and the scoring is pycocotools' own
``COCOeval``; the engine is a fake that answers with given boxes, so no card and no model.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

from scripts.bench import pose_precision_compare as pose
from src.clients.frame_engine import EngineAnswer
from src.domain import frame_engine_outputs as out


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'bench' / 'pose_precision_compare.py'
JOINTS = 17
MODEL = 'yolo26_small_pose'
WIDTH, HEIGHT = 640, 480


def person(left: int, top: int) -> list[float]:
    """Seventeen key points in pixels, a grid 200 wide and 160 high, all visible."""
    flat: list[float] = []
    for joint in range(JOINTS):
        flat += [left + 40.0 * (joint % 6), top + 80.0 * (joint // 6), 2.0]
    return flat


PEOPLE = {1: [person(60, 40)], 2: [person(60, 40), person(360, 200)], 3: []}


@pytest.fixture
def coco_file(tmp_path: Path) -> Path:
    images: list[dict[str, Any]] = [
        {'id': i, 'file_name': f'{i:012d}.jpg', 'width': WIDTH, 'height': HEIGHT} for i in PEOPLE
    ]
    anns: list[dict[str, Any]] = []
    for image_id, people in PEOPLE.items():
        for keypoints in people:
            xs, ys = keypoints[0::3], keypoints[1::3]
            box = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
            anns.append(
                {
                    'id': len(anns) + 1,
                    'image_id': image_id,
                    'category_id': 1,
                    'iscrowd': 0,
                    'bbox': box,
                    'area': box[2] * box[3],
                    'num_keypoints': JOINTS,
                    'keypoints': keypoints,
                }
            )
    path = tmp_path / 'person_keypoints.json'
    categories = [{'id': 1, 'name': 'person', 'keypoints': [f'k{i}' for i in range(JOINTS)]}]
    path.write_text(
        json.dumps({'info': {}, 'images': images, 'annotations': anns, 'categories': categories})
    )
    (tmp_path / 'photos').mkdir()
    for image in images:
        (tmp_path / 'photos' / image['file_name']).write_bytes(str(image['id']).encode())
    return path


def normalized(keypoints: list[float], shift: float = 0.0) -> list[list[float]]:
    return [
        [(keypoints[i] + shift) / WIDTH, keypoints[i + 1] / HEIGHT, 0.9]
        for i in range(0, len(keypoints), 3)
    ]


class FakeEngine:
    """Answers each photo with the people of :data:`PEOPLE`, each key point moved ``shift`` pixels to the right."""

    def __init__(self, shift: float = 0.0, *, precision: str = 'fp32', size: Any = None) -> None:
        self.shift, self.precision = shift, precision
        self.size = size or [WIDTH, HEIGHT]
        self.executor = 'tensorrt'
        self.not_ok: set[int] = set()
        self.plans: list[Any] = []

    async def process(self, _pool: Any, data: bytes, plan: Any) -> EngineAnswer:
        self.plans.append(plan)
        image = int(data)
        people = PEOPLE[image]
        state: Literal['ok', 'error'] = 'error' if image in self.not_ok else 'ok'
        keypoints = np.array([normalized(k, self.shift) for k in people], dtype=np.float32).reshape(
            len(people), JOINTS * 3
        )
        return EngineAnswer(
            'ok',
            'gpu',
            {'pose': (state, '')},
            {
                out.SIZE: np.array(self.size, dtype=np.int32),
                out.POSE_KEYPOINTS: keypoints,
                out.POSE_SCORES: np.array([0.9, 0.8][: len(people)], dtype=np.float32),
            },
        )

    def page(self, _url: str) -> str:
        labels = f'model="{MODEL}",executor="{self.executor}",precision="{self.precision}"'
        return (
            '# TYPE op_frame_engine_model_accuracy_ratio gauge\n'
            f'op_frame_engine_model_accuracy_ratio{{{labels},metric="none",card="",dataset=""}} -1\n'
        )


class FakePool:
    def __init__(self, **_kwargs: Any) -> None: ...

    async def initialize(self) -> None: ...

    async def close(self) -> None: ...


def plan_file(tmp_path: Path) -> Path:
    path = tmp_path / 'only_pose.json'
    path.write_text(
        json.dumps(
            {
                'version': 1,
                'branches': ['pose'],
                'crops': 'none',
                'pose': {'model': MODEL, 'input_size': 640, 'letterbox_fill': 114},
            }
        )
    )
    return path


def capture(
    monkeypatch: pytest.MonkeyPatch,
    coco_file: Path,
    engine: FakeEngine,
    name: str,
    *extra: str,
) -> tuple[int, Path]:
    tmp = coco_file.parent
    monkeypatch.setattr(pose.fe, 'process', engine.process)
    monkeypatch.setattr(pose, 'AsyncModelPool', FakePool)
    monkeypatch.setattr(pose, 'read_page', engine.page)
    target = tmp / f'{name}.jsonl'
    code = pose.main(
        [
            'capture',
            *('--root', str(tmp / 'photos'), '--annotations', str(coco_file)),
            *('--url', 'engine:4613', '--metrics-url', 'http://engine/metrics'),
            *('--plan', str(plan_file(tmp)), '--out', str(target)),
            *extra,
        ]
    )
    return code, target


def compare(coco_file: Path, fp32: Path, fp16: Path, *extra: str) -> int:
    return pose.main(
        [
            'compare',
            *('--annotations', str(coco_file), '--fp32', str(fp32), '--fp16', str(fp16)),
            *extra,
        ]
    )


@pytest.fixture
def arms(monkeypatch: pytest.MonkeyPatch, coco_file: Path) -> tuple[Path, Path]:
    _, fp32 = capture(monkeypatch, coco_file, FakeEngine(), 'fp32')
    _, fp16 = capture(monkeypatch, coco_file, FakeEngine(precision='fp16'), 'fp16')
    return fp32, fp16


def rewrite(arm: Path, change: Any) -> None:
    lines = [json.loads(line) for line in arm.read_text().splitlines()]
    change(lines)
    arm.write_text(''.join(json.dumps(line) + '\n' for line in lines))


def test_the_right_answers_score_one_and_keep_the_whole_of_fp32(
    coco_file: Path, arms: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    result = coco_file.parent / 'result.json'
    assert compare(coco_file, *arms, '--out', str(result)) == 0
    found = json.loads(result.read_text())
    assert found['fp32']['ap'] == pytest.approx(1.0)
    assert found['fp16']['ap'] == pytest.approx(1.0)
    assert found['ratio'] == pytest.approx(1.0)
    assert (found['photos'], found['executor'], found['pose_model']) == (3, 'tensorrt', MODEL)
    assert 'keeps' in capsys.readouterr().out


def test_key_points_moved_off_their_places_break_the_bar(
    monkeypatch: pytest.MonkeyPatch, coco_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, fp32 = capture(monkeypatch, coco_file, FakeEngine(), 'fp32')
    _, fp16 = capture(monkeypatch, coco_file, FakeEngine(30.0, precision='fp16'), 'fp16')
    assert compare(coco_file, fp32, fp16) == 1
    assert 'below the bar' in capsys.readouterr().out


def test_the_capture_asks_at_the_low_threshold_an_average_precision_needs(
    monkeypatch: pytest.MonkeyPatch, coco_file: Path
) -> None:
    engine = FakeEngine()
    code, arm = capture(monkeypatch, coco_file, engine, 'fp32')
    assert code == 0
    assert {plan.pose.suppression.conf for plan in engine.plans} == {0.001}
    header = json.loads(arm.read_text().splitlines()[0])
    assert header['executor'] == 'tensorrt'
    assert header['precision'] == 'fp32'
    assert header['plan']['pose']['suppression'] == {'conf': 0.001}


def test_an_answer_whose_size_is_not_the_annotated_photo_is_refused(
    monkeypatch: pytest.MonkeyPatch, coco_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = capture(monkeypatch, coco_file, FakeEngine(size=[HEIGHT, WIDTH]), 'fp32')
    assert code == 1
    assert '480x640, the annotations say 640x480' in capsys.readouterr().out


def test_a_photo_the_engine_did_not_answer_fails_the_capture_and_the_compare(
    monkeypatch: pytest.MonkeyPatch, coco_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = FakeEngine(precision='fp16')
    broken.not_ok = {2}
    _, fp32 = capture(monkeypatch, coco_file, FakeEngine(), 'fp32')
    code, fp16 = capture(monkeypatch, coco_file, broken, 'fp16')
    assert code == 1
    assert compare(coco_file, fp32, fp16) == 2
    assert 'was not answered' in capsys.readouterr().err


def test_a_model_the_metrics_page_does_not_show_is_refused(
    monkeypatch: pytest.MonkeyPatch, coco_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine = FakeEngine()
    monkeypatch.setattr(engine, 'page', lambda _url: '')
    code, arm = capture(monkeypatch, coco_file, engine, 'fp32')
    assert code == 2
    assert not arm.exists()
    assert MODEL in capsys.readouterr().err


def _same_precision(lines: list[dict[str, Any]]) -> None:
    lines[0]['precision'] = 'fp32'


def _other_executor(lines: list[dict[str, Any]]) -> None:
    lines[0]['executor'] = 'rust'


def _other_plan(lines: list[dict[str, Any]]) -> None:
    lines[0]['plan']['pose']['input_size'] = 960


def _a_photo_less(lines: list[dict[str, Any]]) -> None:
    del lines[-1]


@pytest.mark.parametrize(
    ('change', 'says'),
    [
        (_same_precision, 'fp16 arm ran at fp32'),
        (_other_executor, 'executor'),
        (_other_plan, 'plan'),
        (_a_photo_less, 'photos'),
    ],
)
def test_two_arms_that_are_not_the_same_run_but_for_precision_are_refused(
    coco_file: Path,
    arms: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    change: Any,
    says: str,
) -> None:
    rewrite(arms[1], change)
    assert compare(coco_file, *arms) == 2
    assert says in capsys.readouterr().err


def test_arms_scored_against_another_annotations_file_are_refused(
    coco_file: Path, arms: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    coco_file.write_text(coco_file.read_text() + '\n')
    assert compare(coco_file, *arms) == 2
    assert 'annotations' in capsys.readouterr().err


def test_an_fp32_arm_that_finds_nobody_gives_no_ratio(
    monkeypatch: pytest.MonkeyPatch, coco_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, fp32 = capture(monkeypatch, coco_file, FakeEngine(3000.0), 'fp32')
    _, fp16 = capture(monkeypatch, coco_file, FakeEngine(precision='fp16'), 'fp16')
    assert compare(coco_file, fp32, fp16) == 2
    assert 'no ratio' in capsys.readouterr().err


def test_help_names_both_commands() -> None:
    done = subprocess.run(
        [sys.executable, str(SCRIPT), '--help'],
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert 'capture' in done.stdout
    assert 'compare' in done.stdout
