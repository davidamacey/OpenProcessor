"""Offline tests of the plate-detector run helpers (run R-DET): IoU match, floor fit, corrected precision,
readable-height fit, and the training spec. No GPU, no network, no model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


pytest.importorskip('scipy')

from scripts.research.identity_text import detector_scoring as ds, height_fit as hf


TRAINER_DIR = Path(__file__).resolve().parents[2] / 'docker' / 'trainer'


def box(x, y, w, h):
    return (float(x), float(y), float(x + w), float(y + h))


# ---- IoU and matching --------------------------------------------------------------------------------


def test_iou_of_identical_disjoint_and_half_overlapping_boxes():
    assert ds.iou(box(0, 0, 10, 10), box(0, 0, 10, 10)) == 1.0
    assert ds.iou(box(0, 0, 10, 10), box(20, 20, 5, 5)) == 0.0
    assert ds.iou(box(0, 0, 10, 10), box(5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_a_prediction_matches_the_truth_at_iou_half_and_not_below():
    t = [ds.Truth(box(0, 0, 100, 20), eligible=True)]
    hit = ds.match_image([ds.Pred(0.9, box(0, 0, 100, 10))], t)  # IoU exactly 0.5
    assert [o.kind for o in hit.outcomes] == ['tp']
    miss = ds.match_image([ds.Pred(0.9, box(0, 0, 100, 9))], t)  # IoU 0.45
    assert [o.kind for o in miss.outcomes] == ['fp']
    assert miss.n_eligible == 1


def test_one_prediction_per_truth_the_higher_confidence_wins_and_the_second_is_a_false_positive():
    t = [ds.Truth(box(0, 0, 100, 20), eligible=True)]
    preds = [ds.Pred(0.4, box(1, 0, 100, 20)), ds.Pred(0.8, box(0, 0, 100, 20))]
    kinds = {o.conf: o.kind for o in ds.match_image(preds, t).outcomes}
    assert kinds == {0.8: 'tp', 0.4: 'fp'}


def test_a_detection_on_a_too_small_truth_is_ignored_and_the_truth_is_not_required():
    t = [ds.Truth(box(0, 0, 30, 8), eligible=False)]
    m = ds.match_image([ds.Pred(0.7, box(0, 0, 30, 8))], t)
    assert [o.kind for o in m.outcomes] == ['ignored']
    assert m.n_eligible == 0


def test_seen_height_scales_down_to_the_detector_input_and_never_up():
    assert ds.seen_height(40, width=1280, height=640) == pytest.approx(20)
    assert ds.seen_height(40, width=320, height=200) == pytest.approx(40)


# ---- floor fit and scoring ---------------------------------------------------------------------------


def outcomes(spec):
    return [ds.Outcome(conf, kind) for conf, kind in spec]


def test_floor_is_the_confidence_of_the_kth_true_positive_for_the_target_recall():
    o = outcomes([(0.9, 'tp'), (0.8, 'tp'), (0.7, 'fp'), (0.6, 'tp'), (0.5, 'tp')])
    # 4 eligible truths, target 0.75 -> 3 true positives needed -> the third highest tp confidence
    assert ds.fit_floor(o, n_eligible=4, target_recall=0.75) == 0.6


def test_floor_is_none_when_the_target_recall_is_never_reached():
    assert ds.fit_floor(outcomes([(0.9, 'tp')]), n_eligible=4, target_recall=0.75) is None


def test_floor_for_ninety_percent_of_ten_truths_needs_nine_matches_not_eight_point_nine():
    o = outcomes([(1 - i / 100, 'tp') for i in range(9)] + [(0.1, 'fp')])
    assert ds.fit_floor(o, n_eligible=10, target_recall=0.9) == pytest.approx(0.92)


def test_score_at_floor_counts_recall_precision_and_ignores_ignored():
    o = outcomes([(0.9, 'tp'), (0.8, 'fp'), (0.7, 'ignored'), (0.6, 'tp'), (0.2, 'fp')])
    s = ds.score_at(o, n_eligible=4, floor=0.6)
    assert (s['tp'], s['fp'], s['fn']) == (2, 1, 2)
    assert s['recall']['rate'] == 0.5
    assert s['precision']['rate'] == pytest.approx(2 / 3)
    lo, hi = s['precision']['lo'], s['precision']['hi']
    assert 0 < lo < 2 / 3 < hi < 1


def test_the_floor_is_inclusive():
    s = ds.score_at(outcomes([(0.5, 'tp')]), n_eligible=1, floor=0.5)
    assert s['tp'] == 1


# ---- corrected precision -----------------------------------------------------------------------------


def test_corrected_precision_adds_the_confirmed_share_of_false_positives():
    c = ds.corrected_precision(tp=800, fp_total=100, checked=50, confirmed_real=25)
    assert c['raw'] == pytest.approx(800 / 900)
    assert c['corrected'] == pytest.approx((800 + 50) / 900)
    assert c['corrected_lo'] < c['corrected'] < c['corrected_hi']


def test_corrected_precision_with_no_false_positives_is_the_raw_one():
    c = ds.corrected_precision(tp=10, fp_total=0, checked=0, confirmed_real=0)
    assert c['raw'] == c['corrected'] == 1.0


def test_corrected_precision_refuses_a_confirmed_count_above_the_checked_count():
    with pytest.raises(ValueError, match='more confirmed'):
        ds.corrected_precision(tp=10, fp_total=5, checked=2, confirmed_real=3)


def test_false_positive_sample_is_everything_up_to_the_limit_and_seeded_above_it():
    ids = [f'f{i}' for i in range(300)]
    assert ds.sample_false_positives(ids[:150], limit=200, seed=1) == sorted(ids[:150])
    a = ds.sample_false_positives(ids, limit=200, seed=20261205)
    assert a == ds.sample_false_positives(list(reversed(ids)), limit=200, seed=20261205)
    assert len(a) == 200
    assert a != ds.sample_false_positives(ids, limit=200, seed=7)


# ---- YOLO labels -------------------------------------------------------------------------------------


def test_yolo_label_lines_become_pixel_boxes():
    lines = '0 0.5 0.5 0.2 0.1\n'
    (b,) = ds.yolo_boxes(lines, width=1000, height=500)
    assert b == pytest.approx((400.0, 225.0, 600.0, 275.0))


# ---- readable height ---------------------------------------------------------------------------------


def test_downscale_factor_gives_the_target_box_height_and_never_upscales():
    assert hf.scale_for_height(box_h=64, target_h=16) == 0.25
    assert hf.scale_for_height(box_h=10, target_h=16) is None
    assert hf.scale_for_height(box_h=16, target_h=16) == 1.0


G1 = {'plate': 397 / 444, 'todays': 330 / 444}


def rate_rows(rates):
    return {level: {'n': 100, 'k': round(r * 100)} for level, r in rates.items()}


def test_fitted_height_is_the_smallest_level_that_meets_the_bar_and_all_levels_above():
    levels = {8: 0.2, 10: 0.5, 12: 0.9, 14: 0.85, 16: 0.9, 20: 0.95}
    # 12 meets 0.894, 14 does not, so the fit starts at 16
    assert hf.fitted_height(rate_rows(levels), bar=0.894) == 16


def test_fitted_height_is_none_when_the_largest_level_misses_the_bar():
    assert hf.fitted_height(rate_rows({8: 0.1, 16: 0.5}), bar=0.894) is None


def test_floors_from_the_fitted_height_follow_the_registered_rule():
    out = hf.floors({'plate': 16, 'todays': 14})
    assert out == {'h_fit': 16, 'read_min_px': 16, 'vehicle_min_px': 267}  # ceil(16 / 0.06)


def test_floors_stay_at_the_starting_values_when_a_reader_has_no_fit():
    assert hf.floors({'plate': None, 'todays': 12}) == {
        'h_fit': None,
        'read_min_px': 16,
        'vehicle_min_px': 280,
    }


# ---- the training spec -------------------------------------------------------------------------------


@pytest.fixture
def trainer_path():
    sys.path.insert(0, str(TRAINER_DIR))
    yield
    sys.path.remove(str(TRAINER_DIR))


def test_recipe_is_the_nano_profile_with_the_registered_changes():
    from scripts.research.identity_text import train_plate_detector as t
    from src.services.training.profiles import PROFILES_YOLO26

    nano = {k: v for k, v in PROFILES_YOLO26['nano'].items() if k != 'model_size'}
    assert {k: v for k, v in t.RECIPE.items() if k not in {'epochs', 'seed', 'patience'}} == {
        k: v for k, v in nano.items() if k not in {'epochs', 'patience'}
    }
    assert (t.RECIPE['epochs'], t.RECIPE['patience'], t.RECIPE['seed']) == (100, 20, 20261205)
    assert PROFILES_YOLO26['nano']['model_size'] == t.MODEL_SIZE == 'n'


def test_job_spec_passes_the_trainer_validation_and_carries_the_registered_recipe(
    trainer_path, tmp_path
):
    from job_spec import parse_and_validate_spec

    from scripts.research.identity_text import train_plate_detector as t

    export = tmp_path / 'set'
    export.mkdir()
    raw = t.build_job_spec(export, weights=Path('/w/yolo26n.pt'), gpu='0', run_name='r-det')
    spec = parse_and_validate_spec('r-det', raw)
    assert (spec.model_family, spec.model_size, spec.profile) == ('yolo26', 'n', 'custom')
    assert spec.hyperparameters['model'] == '/w/yolo26n.pt'
    assert spec.hyperparameters['epochs'] == 100
    assert spec.hyperparameters['optimizer'] == 'MuSGD'
    assert spec.cuda_visible_devices == '0'
    assert spec.project is None  # no project: the private store is never mounted
    json.dumps(raw)


def test_gpu_one_is_refused():
    from scripts.research.identity_text import train_plate_detector as t

    for bad in ('1', '0,1', '2,1'):
        with pytest.raises(ValueError, match='GPU 1 is never used'):
            t.build_job_spec(Path(), weights=Path('w.pt'), gpu=bad, run_name='x')


def test_the_training_data_is_the_public_set_only(trainer_path, tmp_path):
    from scripts.research.identity_text import train_plate_detector as t

    with pytest.raises(ValueError, match='not the fetched public set'):
        t.check_public_set(tmp_path)  # no manifest-complete marker
    (tmp_path / 'data.yaml').write_text(
        'train: images/train\nval: images/validation\ntest: images/test\n'
    )
    (tmp_path / 'ATTRIBUTION.csv').write_text('image_id,original_url,author,license\n')
    t.check_public_set(tmp_path)


# ---- scoring a split with a stand-in predictor -------------------------------------------------------


def _make_set(root: Path) -> None:
    from PIL import Image

    for split, ids in {'validation': ['v1_c0', 'v1'], 'test': ['t1_c0', 't1']}.items():
        (root / 'images' / split).mkdir(parents=True)
        (root / 'labels' / split).mkdir(parents=True)
        for i in ids:
            Image.new('RGB', (400, 200), 'white').save(root / 'images' / split / f'{i}.jpg')
            # one plate 80 x 40 px at the centre: readable (40 px high)
            (root / 'labels' / split / f'{i}.txt').write_text('0 0.5 0.5 0.2 0.2\n')


def test_score_split_separates_cuts_from_frames_and_counts_eligible_truths(tmp_path):
    from scripts.research.identity_text import score_plate_detector as sp

    _make_set(tmp_path)
    assert sp.image_ids(tmp_path, 'test', 'cuts') == ['t1_c0']
    assert sp.image_ids(tmp_path, 'test', 'frames') == ['t1']

    def predict(paths):
        return {
            p: [ds.Pred(0.9, (160.0, 80.0, 240.0, 120.0)), ds.Pred(0.3, (0.0, 0.0, 20.0, 20.0))]
            for p in paths
        }

    outcomes, n_eligible, per_image = sp.score_split(tmp_path, 'test', 'cuts', predict)
    assert n_eligible == 1
    assert sorted(o.kind for o in outcomes) == ['fp', 'tp']
    fps = sp.false_positive_boxes(per_image, floor=0.2)
    assert list(fps) == ['t1_c0__0']
    assert sp.false_positive_boxes(per_image, floor=0.5) == {}


def test_a_truth_under_sixteen_seen_pixels_is_not_eligible(tmp_path):
    from PIL import Image

    from scripts.research.identity_text import score_plate_detector as sp

    (tmp_path / 'images/test').mkdir(parents=True)
    (tmp_path / 'labels/test').mkdir(parents=True)
    Image.new('RGB', (1280, 640), 'white').save(tmp_path / 'images/test/a.jpg')
    # 20 px high in a 1280 px frame -> 10 px at the detector's 640 input
    (tmp_path / 'labels/test/a.txt').write_text(f'0 0.5 0.5 0.1 {20 / 640}\n')
    (t,) = sp.truths_of(tmp_path, 'test', 'a')
    assert not t.eligible


def test_correct_sets_bar_one_from_the_corrected_precision(tmp_path):
    import argparse

    from scripts.research.identity_text import score_plate_detector as sp

    agg = tmp_path / 'aggregates.json'
    agg.write_text(
        json.dumps(
            {
                'floor': 0.4,
                'test': {
                    'cuts': {
                        'tp': 90,
                        'fp': 20,
                        'recall': {'rate': 0.92},
                        'precision': {'rate': 0.82},
                    }
                },
                'met': {'bar1_raw': False, 'bar2': True},
            }
        )
    )
    out = sp.run_correct(argparse.Namespace(aggregates=agg, checked=20, confirmed=18))
    assert out['corrected']['corrected'] == pytest.approx((90 + 20 * 0.9) / 110)
    assert out['met']['bar1'] is True


def test_level_rates_count_exact_readings_per_level():
    got = hf.level_rates([(8, False), (8, True), (16, True)])
    assert got == {8: {'n': 2, 'k': 1}, 16: {'n': 1, 'k': 1}}


def test_the_g1_bars_are_the_plan_counts_over_444():
    assert hf.G1_BARS['plate'] == pytest.approx(397 / 444)
    assert hf.G1_BARS['todays'] == pytest.approx(330 / 444)


def test_ladder_items_scale_the_photo_so_the_box_has_the_level_height(tmp_path):
    import cv2
    import numpy as np

    from scripts.research.identity_text import height_ladder

    folder = tmp_path / 'endtoend' / 'us'
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / 'a.jpg'), np.full((400, 600, 3), 200, np.uint8))
    (folder / 'a.txt').write_text('a.jpg\t100\t100\t200\t64\tABC123\n')
    (small,) = height_ladder.ladder_items(tmp_path, 16)  # 64 px plate -> 16 px: scale 0.25
    assert small.crop.shape[:2] == (16, 50)
    assert small.truth == 'ABC123'
    assert height_ladder.ladder_items(tmp_path, 100) == []  # a 64 px plate is never upscaled


def test_the_trainer_lookup_works_for_a_script_mounted_outside_the_repo():
    from scripts.research.identity_text import train_plate_detector as t

    assert t.trainer_dirs(Path('/work/train_plate_detector.py')) == (Path('/app'),)
    repo_script = Path('/r/scripts/research/identity_text/train_plate_detector.py')
    assert t.trainer_dirs(repo_script) == (Path('/app'), Path('/r/docker/trainer'))


def test_the_predictor_runs_the_model_in_chunks_not_one_batch_per_split(monkeypatch, tmp_path):
    import types

    from scripts.research.identity_text import score_plate_detector as sp

    calls: list[int] = []

    class _Boxes:
        xyxy = types.SimpleNamespace(tolist=lambda: [[0.0, 0.0, 10.0, 10.0]])
        conf = types.SimpleNamespace(tolist=lambda: [0.5])

    class _Model:
        def __init__(self, _weights):
            pass

        def predict(self, sources, **_kwargs):
            calls.append(len(sources))
            return [types.SimpleNamespace(boxes=_Boxes()) for _ in sources]

    monkeypatch.setitem(sys.modules, 'ultralytics', types.SimpleNamespace(YOLO=_Model))
    predict = sp.ultralytics_predictor(tmp_path / 'w.pt', '0')
    paths = [tmp_path / f'{i}.jpg' for i in range(sp.PREDICT_CHUNK * 2 + 3)]
    out = predict(paths)
    assert calls == [sp.PREDICT_CHUNK, sp.PREDICT_CHUNK, 3]
    assert list(out) == paths
