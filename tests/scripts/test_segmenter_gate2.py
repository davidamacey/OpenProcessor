"""The Gate 2 script of the Rust segmenter (``scripts/validation/segmenter_gate2.py``): the quality
bars and the wire checks are pure and tested here; the three steps run against the in-process stand-in
segmenter (``docker/test/fake_segmenter.py``). The GPU run itself is the coordinator's."""

from __future__ import annotations

import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'validation'))
sys.path.insert(0, str(ROOT / 'docker' / 'test'))

import fake_segmenter
import segmenter_gate2 as gate
import segmenter_parity as parity

from src.services.detection.segmenter_http import SegmentCandidateData


if TYPE_CHECKING:
    from collections.abc import Iterator

SQUARE = ((0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5))
SHIFTED = ((0.2, 0.1), (0.6, 0.1), (0.6, 0.5), (0.2, 0.5))


def _cand(score: float = 0.9, poly: Any = SQUARE, box: Any = (0.1, 0.1, 0.5, 0.5)) -> parity.Cand:
    return parity.Cand(box, score, poly)


def test_box_and_polygon_iou_are_the_areas_of_overlap_over_union() -> None:
    assert parity.box_iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0
    assert parity.box_iou((0, 0, 0.5, 1), (0.5, 0, 1, 1)) == 0.0
    assert parity.box_iou((0, 0, 1, 1), (0, 0, 0.5, 1)) == pytest.approx(0.5)
    assert parity.polygon_iou(SQUARE, SQUARE) == 1.0
    # shifted by a quarter of the width: intersection 0.3 x 0.4, union 0.5 x 0.4 + 0.1 x 0.4
    assert parity.polygon_iou(SQUARE, SHIFTED) == pytest.approx(0.6, abs=0.02)


def test_matching_is_one_to_one_by_box_overlap_best_reference_score_first() -> None:
    ref = [_cand(0.9), _cand(0.7, box=(0.6, 0.6, 0.9, 0.9))]
    got = [_cand(0.6, box=(0.61, 0.6, 0.9, 0.9)), _cand(0.8)]
    assert parity.match(ref, got) == [(0, 1), (1, 0)]
    assert parity.match([_cand()], [_cand(box=(0.8, 0.8, 0.9, 0.9))]) == []


def test_identical_answers_pass_every_bar() -> None:
    sets = [[_cand(0.9), _cand(0.6, box=(0.6, 0.6, 0.9, 0.9))], []]
    metrics = parity.compare(sets, sets)
    assert (metrics.mean_mask_iou, metrics.f1, metrics.score_mae) == (1.0, 1.0, 0.0)
    assert all(r.ok for r in parity.verdict(metrics, ap=(40.0, 40.5)))


def test_a_moved_mask_a_missing_detection_and_a_drifting_score_each_fail_their_bar() -> None:
    ref = [[_cand(0.9)]]
    moved = parity.compare(ref, [[_cand(0.9, poly=SHIFTED)]])
    assert not _bar(moved, 'mean matched mask IoU').ok
    missing = parity.compare(ref, [[]])
    assert missing.f1_off_cut == 0.0
    assert not _bar(missing, 'set F1 (off the 0.5 cut)').ok
    drift = parity.compare(ref, [[_cand(0.85)]])
    assert not _bar(drift, 'score MAE').ok
    assert not any(r.name == 'COCO mask AP gap' for r in parity.verdict(drift))
    assert not _bar(drift, 'COCO mask AP gap', ap=(40.0, 38.9)).ok


def _bar(metrics: parity.Metrics, name: str, ap: Any = None) -> parity.BarResult:
    return next(r for r in parity.verdict(metrics, ap=ap or (1.0, 1.0)) if r.name == name)


def test_a_detection_within_the_band_of_the_cut_does_not_count_against_f1() -> None:
    ref = [[_cand(0.9), _cand(0.51, box=(0.6, 0.6, 0.9, 0.9))]]
    got = [[_cand(0.9)]]  # the 0.51 detection fell under the cut in the other service
    metrics = parity.compare(ref, got)
    assert metrics.f1_off_cut == 1.0
    assert metrics.f1 == pytest.approx(2 / 3)
    far = parity.compare([[_cand(0.9), _cand(0.7, box=(0.6, 0.6, 0.9, 0.9))]], got)
    assert far.f1_off_cut == pytest.approx(2 / 3)


def test_a_matched_pair_without_a_polygon_counts_as_zero_overlap_and_is_reported() -> None:
    metrics = parity.compare([[_cand()]], [[_cand(poly=None)]])
    assert (metrics.mean_mask_iou, metrics.missing_polygons) == (0.0, 1)


def test_parallel_lists_of_different_length_are_refused() -> None:
    with pytest.raises(ValueError, match='reference sets'):
        parity.compare([[]], [])


def _wire(**kw: Any) -> SegmentCandidateData:
    base: dict[str, Any] = {
        'bbox_norm': (0.1, 0.1, 0.4, 0.4),
        'score': 0.9,
        'mask_iou': 0.8,
        'mask_polygon': [(0.1, 0.1), (0.4, 0.1), (0.4, 0.4)],
    }
    return SegmentCandidateData(**{**base, **kw})


def test_the_candidate_checks_name_what_the_cascade_could_not_read() -> None:
    assert gate.check_candidates([_wire(), _wire(score=0.8)], max_candidates=4, min_score=0.5) == []
    problems = gate.check_candidates(
        [
            _wire(score=0.6),
            _wire(score=0.9, bbox_norm=(0.5, 0.1, 0.4, 0.4), mask_polygon=[(0.1, 0.1), (0.2, 0.2)]),
            _wire(score=0.3),
        ],
        max_candidates=2,
        min_score=0.5,
    )
    text = ' | '.join(problems)
    for expected in (
        'at most 2',
        'not best first',
        'not ordered',
        'polygon of 2 points',
        'score 0.3',
    ):
        assert expected in text


def test_the_health_check_wants_every_key_and_a_loaded_model() -> None:
    ok = dict.fromkeys(gate.HEALTH_KEYS, 'x') | {'loaded': True}
    assert gate.check_health(ok) == []
    assert any('loaded' in p for p in gate.check_health({**ok, 'loaded': False}))
    assert any(
        "'reason'" in p for p in gate.check_health({k: v for k, v in ok.items() if k != 'reason'})
    )


def test_one_prompt_alone_and_in_a_call_must_give_the_same_answer() -> None:
    assert gate.same_answer([_wire()], [_wire()]) == []
    assert gate.same_answer([_wire()], []) != []
    assert gate.same_answer([_wire()], [_wire(score=0.95)]) != []
    assert gate.same_answer([_wire()], [_wire(bbox_norm=(0.1, 0.1, 0.4, 0.45))]) != []


@pytest.fixture
def stand_in() -> Iterator[str]:
    server = ThreadingHTTPServer(('127.0.0.1', 0), fake_segmenter.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f'http://127.0.0.1:{server.server_address[1]}'
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


@pytest.fixture
def picture(tmp_path: Path) -> Path:
    path = tmp_path / 'a.jpg'
    Image.new('RGB', (64, 48), (120, 130, 140)).save(path)
    return path


def test_the_cascade_and_open_vocab_steps_pass_against_a_service_that_follows_the_contract(
    stand_in: str, picture: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        gate.main(['--url', stand_in, 'cascade', '--image', str(picture), '--prompt', 'wheel']) == 0
    )
    args = ['--url', stand_in, 'open-vocab', '--image', str(picture), '--prompts', 'wheel,door']
    assert gate.main([*args, '--absent', 'unicorn']) == 0
    assert 'PASS open-vocab' in capsys.readouterr().out


def test_a_step_without_a_segmenter_is_a_usage_error_and_an_unreachable_one_is_red(
    picture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_SEGMENTER_URL', raising=False)
    assert gate.main(['cascade', '--image', str(picture), '--prompt', 'x']) == 2
    assert (
        gate.main(
            ['--url', 'http://127.0.0.1:9', 'open-vocab', '--image', str(picture), '--prompts', 'x']
        )
        == 1
    )


def _reference(stand_in: str, picture: Path, tmp_path: Path, *, mutate: bool) -> Path:
    answer = fake_segmenter.segment_prompts(
        {
            'prompts': [{'text_prompt': 'wheel', 'max_candidates': 20, 'min_score': 0.5}],
            'return_masks': True,
        }
    )
    assert answer is not None
    candidates = answer['results'][0]['candidates']
    if mutate:
        candidates = candidates[:1]
    path = tmp_path / 'reference.json'
    path.write_text(
        json.dumps(
            {
                'coco_mask_ap': 40.0,
                'images': [
                    {
                        'image': picture.name,
                        'prompts': [
                            {
                                'prompt': 'wheel',
                                'max_candidates': 20,
                                'min_score': 0.5,
                                'candidates': candidates,
                            }
                        ],
                    }
                ],
            }
        )
    )
    return path


def test_parity_passes_on_the_reference_and_fails_when_a_detection_is_missing(
    stand_in: str, picture: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = ['--url', stand_in, 'parity', '--images', str(picture.parent), '--ap-measured', '40.4']
    same = _reference(stand_in, picture, tmp_path, mutate=False)
    report = tmp_path / 'report.json'
    assert gate.main([*base, '--reference', str(same), '--report', str(report)]) == 0
    assert json.loads(report.read_text())['metrics']['matched'] == 2
    short = _reference(stand_in, picture, tmp_path, mutate=True)
    assert gate.main([*base, '--reference', str(short)]) == 1
    assert 'FAIL set F1' in capsys.readouterr().out
    assert gate.main([*base[:-1], '30.0', '--reference', str(same)]) == 1  # AP gap of 10


def test_write_reference_is_deterministic_refuses_to_overwrite_and_feeds_parity(
    stand_in: str, picture: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ref = tmp_path / 'out' / 'ref.json'
    write = [
        '--url', stand_in, 'parity', '--images', str(picture.parent), '--reference', str(ref),
        '--write-reference', '--reference-url', stand_in, '--prompts', 'wheel', '--absent', 'unicorn',
    ]  # fmt: skip
    assert gate.main(write) == 0
    first = ref.read_bytes()
    assert gate.main(write) == 1  # exists: refused, file untouched
    assert 'pass --force' in capsys.readouterr().out
    assert ref.read_bytes() == first
    assert gate.main([*write, '--force']) == 0
    assert ref.read_bytes() == first  # same service, same inputs, same bytes
    body = json.loads(first)
    assert [p['prompt'] for p in body['images'][0]['prompts']] == ['wheel', 'unicorn']
    assert len(body['images'][0]['sha256']) == 64
    base = ['--url', stand_in, 'parity', '--images', str(picture.parent), '--reference', str(ref)]
    assert gate.main(base) == 0  # the written file is what parity reads


def test_parity_without_a_reference_fails_and_says_how_to_write_it(
    stand_in: str, picture: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / 'none.json'
    args = [
        '--url',
        stand_in,
        'parity',
        '--images',
        str(picture.parent),
        '--reference',
        str(missing),
    ]
    assert gate.main(args) == 1
    assert '--write-reference' in capsys.readouterr().out
