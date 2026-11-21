"""Offline tests of the plate-text research scripts (run R7): metrics, tiers, vote, groups, guards, I/O.

Every plate string here is a canary that fails every plate format (twelve characters), never a real plate.
Needs ``rapidfuzz`` (the run's venv; ``scripts/research/identity_text/requirements.txt``).
"""

from __future__ import annotations

import json

import cv2
import httpx
import numpy as np
import pytest


pytest.importorskip('rapidfuzz')

from scripts.research.identity_text import (
    cut_setp_plates,
    evaluate,
    product,
    read_plates,
    readers,
    score,
    vote,
)
from scripts.research.identity_text.vote import Reading


CAN = 'CANARYAAAA01'  # 12 characters
CAN_B = 'CANARYAAAA07'


def r(
    text: str, mn: float, mean: float | None = None, probs: tuple[float, ...] | None = None
) -> Reading:
    return Reading(text, mn, mn if mean is None else mean, probs)


# ---- metrics -----------------------------------------------------------------------------------------


def test_char_accuracy_and_exact_on_handmade_strings():
    pairs = [
        (CAN, CAN),
        (CAN_B, CAN),
        ('CANARYAAAA', CAN),
    ]  # 0, 1 substitution, 2 deletions of 36 truth chars
    assert score.char_accuracy(pairs) == pytest.approx(1 - 3 / 36)
    assert score.exact(CAN, CAN) is True
    assert score.exact(CAN_B, CAN) is False
    assert score.exact('CANARYAAAAOI', 'CANARYAAAA01') is False
    assert score.exact('CANARYAAAAOI', 'CANARYAAAA01', folded=True) is True


def test_char_accuracy_refuses_an_empty_truth():
    with pytest.raises(ValueError, match='no truth'):
        score.char_accuracy([('', '')])


def test_normalize_is_the_products_text_norm():
    assert product.normalize('ab-12 cd.') == 'AB12CD'


# ---- tiers -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('conf', 'tier'),
    [(0.951, 'confident'), (0.95, 'confident'), (0.949, 'partial'), (None, 'partial')],
)
def test_tier_above_at_and_below_the_cut(conf, tier):
    assert score.assign_tier(CAN, conf, 0.95) == tier


def test_tier_none_without_text():
    assert score.assign_tier('', 0.99, 0.95) == 'none'


def test_risk_coverage_and_the_fitted_cut():
    items = [(0.99, True), (0.98, True), (0.9, True), (0.8, False), (0.7, False), (0.6, True)]
    points = score.risk_coverage(items)
    assert [p.n_kept for p in points] == [1, 2, 3, 4, 5, 6]
    assert score.fit_cut(items, 0.99) == pytest.approx(0.9)
    assert score.fit_cut([(0.5, False)], 0.99) is None


def test_clopper_pearson_two_sided_needs_368_clean_readings_for_a_lower_bound_of_099():
    assert score.clopper_pearson(367, 367)[0] < 0.99
    lo, hi = score.clopper_pearson(368, 368)
    assert lo >= 0.99
    assert hi == 1.0


# ---- the vote ----------------------------------------------------------------------------------------


def test_vote_of_three_readings_beats_a_single_confident_wrong_frame():
    readings = [r(CAN_B, 0.95), r(CAN, 0.80), r(CAN, 0.80)]
    assert vote.best_single_frame(readings).text == CAN_B
    result = vote.confidence_weighted_vote(readings)
    assert result.text == CAN
    assert result.used_fallback is False


def test_vote_uses_per_character_probabilities():
    wrong = r(CAN_B, 0.99, 0.99, (0.99,) * 11 + (0.30,))
    right = r(CAN, 0.60, 0.80, (0.9,) * 11 + (0.60,))
    other = r(CAN_B, 0.99, 0.99, (0.99,) * 11 + (0.30,))
    assert vote.confidence_weighted_vote([wrong, right, other]).text == CAN_B  # 0.30 + 0.30 > 0.60
    assert vote.confidence_weighted_vote([wrong, right]).text == CAN  # 0.60 > 0.30


def test_one_reading_is_returned_as_the_best_frame():
    result = vote.confidence_weighted_vote([r(CAN, 0.5)])
    assert (result.text, result.n_readings, result.used_fallback) == (CAN, 1, True)


def test_two_equal_readings_vote_for_themselves():
    result = vote.confidence_weighted_vote([r(CAN, 0.4), r(CAN, 0.9)])
    assert result.text == CAN
    assert result.used_fallback is False


def test_an_exact_tie_falls_back_to_the_best_single_frame():
    result = vote.confidence_weighted_vote([r(CAN, 0.8), r(CAN_B, 0.8)])
    assert result.used_fallback is True
    assert result.text == CAN  # equal confidences: the first reading is the best frame


def test_vote_recovers_a_dropped_character_and_drops_a_spurious_one():
    dropped = r('CANARYAAAA1', 0.7)
    assert vote.confidence_weighted_vote([r(CAN, 0.7), dropped, r(CAN, 0.7)]).text == CAN
    spurious = r('CANARYAAAA01X', 0.7)
    assert vote.confidence_weighted_vote([r(CAN, 0.7), spurious, r(CAN, 0.7)]).text == CAN


def test_vote_refuses_no_readings():
    with pytest.raises(ValueError, match='no readings'):
        vote.confidence_weighted_vote([])


# ---- groups ------------------------------------------------------------------------------------------


def test_same_plate_groups_count_three_or_more_and_not_two():
    settled = {f'a{i}': CAN for i in range(3)} | {f'b{i}': CAN_B for i in range(2)} | {'c': ''}
    groups = score.same_plate_groups(settled)
    assert list(groups) == [CAN]
    assert groups[CAN] == ['a0', 'a1', 'a2']


def test_thirty_groups_is_measured_and_twenty_nine_is_not():
    assert score.vote_measurable(30) is True
    assert score.vote_measurable(29) is False


# ---- splits and intervals ----------------------------------------------------------------------------


def test_split_is_seeded_halved_per_region_and_stable():
    ids = {'us': [f'u{i}' for i in range(10)], 'eu': [f'e{i}' for i in range(5)]}
    a, b = score.split_dev_test(ids), score.split_dev_test(ids)
    assert a == b
    assert sum(v == 'dev' for k, v in a.items() if k.startswith('u')) == 5
    assert sum(v == 'dev' for k, v in a.items() if k.startswith('e')) == 3
    assert score.split_dev_test(ids, seed=1) != a


def test_paired_bootstrap_excludes_zero_for_a_clear_gain_and_clusters_resample_whole():
    a, b = [1.0] * 40 + [0.0] * 10, [1.0] * 20 + [0.0] * 30
    diff, lo, _hi = score.paired_bootstrap(a, b, resamples=2000)
    assert diff == pytest.approx(0.4)
    assert lo > 0
    clusters = [f'c{i // 5}' for i in range(50)]
    d2, lo2, hi2 = score.paired_bootstrap(a, b, clusters=clusters, resamples=2000)
    assert d2 == pytest.approx(0.4)
    assert lo2 <= d2 <= hi2


def test_mcnemar_exact_is_one_for_no_discordance_and_small_for_a_lopsided_one():
    assert score.mcnemar_exact(0, 0) == 1.0
    assert score.mcnemar_exact(20, 2) < 0.001


# ---- the no-plate-string guard -----------------------------------------------------------------------


def test_a_score_file_that_holds_a_plate_string_is_refused(tmp_path):
    with pytest.raises(ValueError, match='refused'):
        score.write_aggregates(
            tmp_path / 'a.json', {'readers': {'x': {'example': CAN}}}, root=tmp_path
        )
    with pytest.raises(ValueError, match='refused'):
        score.write_aggregates(tmp_path / 'a.json', {'list': [1, [CAN]]}, root=tmp_path)
    assert not (tmp_path / 'a.json').exists()


def test_a_score_file_of_numbers_and_identifiers_is_written(tmp_path):
    score.write_aggregates(
        tmp_path / 'sub' / 'a.json',
        {'readers': {'cct-s-v2-global-model': {'n': 3, 'rate': 0.5}}},
        root=tmp_path,
    )
    assert (
        json.loads((tmp_path / 'sub' / 'a.json').read_text())['readers']['cct-s-v2-global-model'][
            'n'
        ]
        == 3
    )


def test_an_output_path_outside_the_run_folder_is_refused(tmp_path):
    with pytest.raises(ValueError, match='outside'):
        score.write_aggregates(tmp_path.parent / 'elsewhere.json', {'n': 1}, root=tmp_path)


# ---- today's reader through the stack ----------------------------------------------------------------


def _stack(lines: list[dict]) -> readers.StackReader:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == '/ocr/predict'
        assert request.url.params['filter_by_score'] == 'false'
        return httpx.Response(200, json={'status': 'success', 'regions': lines})

    return readers.StackReader('http://stack', httpx.Client(transport=httpx.MockTransport(handler)))


def _line(text: str, box: list[float], rec: float) -> dict:
    return {'text': text, 'box_normalized': box, 'det_score': 0.9, 'rec_score': rec}


def test_todays_reader_keeps_the_tall_line_and_drops_header_small_print():
    reader = _stack(
        [
            _line('Header', [0.2, 0.15, 0.8, 0.25], 0.99),
            _line('ab-12 cd', [0.1, 0.4, 0.9, 0.85], 0.88),
        ]
    )
    out = reader.read(np.zeros((60, 200, 3), np.uint8))
    assert out.text == 'AB12CD'
    assert out.conf_min == pytest.approx(0.88)
    assert out.conf_kind == 'line_score'
    assert out.char_probs is None


def test_todays_reader_reports_no_reading_for_no_lines():
    assert _stack([]).read(np.zeros((60, 200, 3), np.uint8)).text == ''


def test_todays_reader_fails_closed_on_a_stack_error():
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(502)))
    with pytest.raises(httpx.HTTPStatusError):
        readers.StackReader('http://stack', client).read(np.zeros((60, 200, 3), np.uint8))


# ---- data readers ------------------------------------------------------------------------------------


def test_load_openalpr_cuts_the_box_and_normalizes_the_truth(tmp_path):
    for region in ('us', 'eu', 'br'):
        folder = tmp_path / 'endtoend' / region
        folder.mkdir(parents=True)
        for k in range(2):
            img = np.zeros((100, 200, 3), np.uint8)
            cv2.imwrite(str(folder / f'{k}.jpg'), img)
            (folder / f'{k}.txt').write_text(f'{k}.jpg\t10\t20\t60\t30\tab-12 cd\n')
    items = read_plates.load_openalpr(tmp_path)
    assert len(items) == 6
    assert items[0].crop.shape[:2] == (30, 60)
    assert items[0].truth == 'AB12CD'
    assert len(read_plates.load_openalpr(tmp_path, limit=3)) == 3


def test_load_setp_keeps_only_legible_settled_crops(tmp_path):
    (tmp_path / 'crops').mkdir()
    rows = []
    for i in range(3):
        cv2.imwrite(str(tmp_path / 'crops' / f'p{i}.jpg'), np.zeros((20, 40, 3), np.uint8))
        rows.append({'ref': f'p{i}', 'file': f'crops/p{i}.jpg', 'taken_utc': None})
    (tmp_path / 'manifest.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in rows))
    truth = tmp_path / 'settled.jsonl'
    truth.write_text(
        json.dumps({'ref': 'p0', 'text': 'ab 12', 'legible': True})
        + '\n'
        + json.dumps({'ref': 'p1', 'text': '', 'legible': False})
        + '\n'
    )
    items = read_plates.load_setp(tmp_path, truth)
    assert [(i.id, i.truth) for i in items] == [('p0', 'AB12')]


def test_cut_setp_pages_through_regions_and_writes_manifest_and_instruction(tmp_path):
    pages = {
        None: {
            'items': [
                {
                    'crop_id': 'c1',
                    'capture': {'taken_utc': 't1'},
                    'region_boxes': [{'box_id': 'b1'}, {}],
                }
            ],
            'next_cursor': 'n',
        },
        'n': {
            'items': [{'crop_id': 'c2', 'capture': None, 'region_boxes': [{'box_id': 'b2'}]}],
            'next_cursor': None,
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/regions'):
            return httpx.Response(200, json=pages[request.url.params.get('cursor')])
        assert request.url.path.endswith('/region_thumbnail')
        return httpx.Response(200, content=b'jpegbytes')

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        boxes = sorted(cut_setp_plates.region_boxes(client, 'http://s', 'proj', None))
        assert boxes == [('c1', 'b1', 't1'), ('c2', 'b2', None)]
        assert cut_setp_plates.cut(client, 'http://s', 'proj', tmp_path, boxes) == 2
    assert (tmp_path / 'crops' / 'p000001.jpg').read_bytes() == b'jpegbytes'
    assert len((tmp_path / 'manifest.jsonl').read_text().splitlines()) == 2
    assert 'Do not guess' in (tmp_path / 'TRANSCRIBE.md').read_text()


# ---- the driver --------------------------------------------------------------------------------------


def _row(text: str, conf: float) -> dict:
    return {'text': text, 'conf_min': conf, 'conf_mean': conf, 'char_probs': None}


def test_vote_block_counts_a_group_the_best_frame_gets_wrong_and_the_vote_gets_right():
    groups = {CAN: [f'p{i}' for i in range(3)], CAN_B: [f'q{i}' for i in range(3)]}
    rows = {
        'p0': _row(CAN_B, 0.95),
        'p1': _row(CAN, 0.8),
        'p2': _row(CAN, 0.8),  # best frame wrong, vote right
        'q0': _row(CAN_B, 0.9),
        'q1': _row(CAN_B, 0.8),
        'q2': _row(CAN_B, 0.7),  # both right
    }
    block = evaluate._vote_block(groups, rows, None)
    assert (block['groups'], block['vote_exact'], block['best_frame_exact']) == (2, 1.0, 0.5)
    assert block['gain_over_best'] == pytest.approx(0.5)
    assert block['mean_single_frame_exact'] == pytest.approx((2 / 3 + 1) / 2)


def test_tier_block_applies_the_cut_and_judges_the_bar_by_the_lower_bound():
    truth = {str(i): CAN for i in range(400)}
    rows = [{'id': str(i), 'text': CAN, 'conf_min': 0.99} for i in range(400)]
    block = evaluate._tier_block(rows, truth, 0.95)
    assert block['n_confident'] == 400
    assert block['bar_met'] is True
    rows[0]['text'] = CAN_B
    assert evaluate._tier_block(rows, truth, 0.95)['bar_met'] is False


def test_an_annotation_naming_a_png_finds_the_jpg_the_set_ships(tmp_path):
    (tmp_path / 'PAG0001.jpg').write_bytes(b'x')
    assert read_plates.photo_path(tmp_path, 'PAG0001.png') == tmp_path / 'PAG0001.jpg'
    assert read_plates.photo_path(tmp_path, 'PAG0001.jpg') == tmp_path / 'PAG0001.jpg'
    with pytest.raises(ValueError, match='no single photo'):
        read_plates.photo_path(tmp_path, 'MISSING.png')
