"""Offline tests of the plate-text research scripts (run R7): metrics, tiers, vote, groups, guards, I/O.

Every plate string here is a canary that fails every plate format (twelve characters), never a real plate.
Needs ``rapidfuzz`` (the run's venv; ``scripts/research/identity_text/requirements.txt``).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import cv2
import httpx
import numpy as np
import pytest


pytest.importorskip('rapidfuzz')

from scripts.research.identity_text import (
    detect_setp_plates,
    evaluate,
    product,
    read_plates,
    readers,
    score,
    setp_inputs,
    vote,
)
from scripts.research.identity_text.vote import Reading


if TYPE_CHECKING:
    from pathlib import Path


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


def test_load_setp_reads_every_crop_of_the_manifest_without_truth(tmp_path):
    (tmp_path / 'crops').mkdir()
    rows = []
    for i in range(3):
        cv2.imwrite(str(tmp_path / 'crops' / f'b{i}.jpg'), np.zeros((20, 40, 3), np.uint8))
        rows.append({'ref': f'b{i}', 'file': f'crops/b{i}.jpg', 'taken_utc': None})
    (tmp_path / 'manifest.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in rows))
    items = read_plates.load_setp(tmp_path)
    assert [(i.id, i.truth) for i in items] == [('b0', None), ('b1', None), ('b2', None)]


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


# ---- set P inputs: bursts, windows, sheets, the two-pass reference -------------------------------------


def test_burst_path_drops_the_first_folder_of_the_source_path():
    assert setp_inputs.burst_path('top/a/b.jpg') == 'a/b.jpg'


def test_a_window_near_the_burst_end_is_shifted_back_and_a_short_burst_is_taken_whole():
    group = [f'p{i}' for i in range(10)]
    assert setp_inputs.burst_window(group, 2, 6) == group[2:8]
    assert setp_inputs.burst_window(group, 8, 6) == group[4:10]  # shifted back, stays inside
    assert setp_inputs.burst_window(group[:4], 3, 6) == group[:4]  # 3 to 5 photos: whole
    assert setp_inputs.burst_window(group[:6], 5, 6) == group[:6]


def _bursts_and_files(n_groups: int = 30):
    groups = [[f'g{g}/p{i}.jpg' for i in range(4 + g % 5)] for g in range(n_groups)]
    files = [
        {'name': f'n{g}.jpg', 'source_rel': f'top/g{g}/p{g % 3}.jpg', 'sha256': 'x', 'bytes': 1}
        for g in range(0, n_groups, 2)
    ]
    files.append({'name': 'solo.jpg', 'source_rel': 'top/none/x.jpg', 'sha256': 'x', 'bytes': 1})
    return files, groups


def test_the_burst_sample_is_seeded_and_only_bursts_with_a_set_p_photo_qualify():
    files, groups = _bursts_and_files()
    a = setp_inputs.build_inputs(files, groups, n_bursts=5, window=6, seed=1)
    b = setp_inputs.build_inputs(files, groups, n_bursts=5, window=6, seed=1)
    c = setp_inputs.build_inputs(files, groups, n_bursts=5, window=6, seed=2)
    assert a == b
    assert a != c
    reader = [x for x in a if x['part'] == 'reader']
    vote_rows = [x for x in a if x['part'] == 'vote']
    assert len(reader) == len(files)
    assert all(x['container_path'].startswith('/setp/') for x in reader)
    assert all(x['container_path'].startswith('/bursts/') for x in vote_rows)
    assert len({x['burst'] for x in vote_rows}) == 5
    assert all(x['burst'] is None for x in reader)
    assert len({x['photo'] for x in a}) == len(a)  # opaque, unique ids


def test_a_burst_window_starts_at_the_set_p_photo_of_that_burst():
    files, groups = _bursts_and_files()
    rows = setp_inputs.build_inputs(files, groups, n_bursts=15, window=2, seed=3)
    by_burst: dict[str, list[str]] = {}
    for x in rows:
        if x['part'] == 'vote':
            by_burst.setdefault(x['burst'], []).append(x['container_path'].removeprefix('/bursts/'))
    for paths in by_burst.values():
        group = next(g for g in groups if paths[0] in g)
        assert paths == group[group.index(paths[0]) : group.index(paths[0]) + 2]


def _crop(h: int = 20, w: int = 60) -> np.ndarray:
    return np.full((h, w, 3), 128, np.uint8)


def test_the_sheet_key_maps_every_tile_to_one_entry_and_the_sheets_folder_stays_blind(tmp_path):
    entries = [('setp', f'b{i:06d}', _crop()) for i in range(14)] + [
        ('pub', f'zz/pub{i}', _crop()) for i in range(3)
    ]
    sheets = tmp_path / 'sheets'
    key = setp_inputs.build_sheets(entries, sheets, seed=7)
    assert len(key) == 17
    assert {(k['sheet'], k['tile']) for k in key} == {(1, t) for t in range(1, 13)} | {
        (2, t) for t in range(1, 6)
    }
    assert sorted((k['kind'], k['id']) for k in key) == sorted((k, i) for k, i, _ in entries)
    names = sorted(p.name for p in sheets.iterdir())
    assert names == ['TRANSCRIBE.md', 'sheet_0001.png', 'sheet_0002.png']
    blob = ''.join(p.name + (p.read_text() if p.suffix == '.md' else '') for p in sheets.iterdir())
    assert 'b0000' not in blob
    assert 'pub' not in blob
    assert 'Do not guess' in (sheets / 'TRANSCRIBE.md').read_text()
    assert cv2.imread(str(sheets / 'sheet_0001.png')) is not None
    # same seed, same order
    again = setp_inputs.build_sheets(entries, tmp_path / 's2', seed=7)
    assert again == key


def _line_ab(sheet: int, tile: int, text: str, legible: bool = True) -> dict:
    return {'sheet': sheet, 'tile': tile, 'text': text, 'legible': legible}


def test_two_pass_agreement_keeps_equal_legible_texts_and_counts_every_exclusion():
    key = [{'sheet': 1, 'tile': t, 'kind': 'setp', 'id': f'b{t}'} for t in range(1, 7)]
    a = [
        _line_ab(1, 1, CAN),
        _line_ab(1, 2, CAN),
        _line_ab(1, 3, '', False),
        _line_ab(1, 4, CAN.lower()),  # normalised to the same text
        _line_ab(1, 5, CAN),
    ]  # tile 6 missing from pass a
    b = [
        _line_ab(1, 1, CAN),
        _line_ab(1, 2, CAN_B),  # disagreement
        _line_ab(1, 3, CAN),
        _line_ab(1, 4, CAN),
        _line_ab(1, 6, CAN),
    ]  # tile 5 missing from pass b
    result = setp_inputs.two_pass_reference(key, a, b)
    assert {k: v['status'] for k, v in result.items()} == {
        ('setp', 'b1'): 'agreed',
        ('setp', 'b2'): 'disagreed',
        ('setp', 'b3'): 'illegible',
        ('setp', 'b4'): 'agreed',
        ('setp', 'b5'): 'missing',
        ('setp', 'b6'): 'missing',
    }
    assert result[('setp', 'b1')]['text'] == CAN
    assert result[('setp', 'b2')]['text'] == ''  # nothing is settled
    assert setp_inputs.count_statuses(result) == {
        'agreed': 2,
        'disagreed': 1,
        'illegible': 1,
        'missing': 2,
    }


def test_a_duplicated_line_in_one_pass_is_ambiguous_and_excluded():
    key = [{'sheet': 1, 'tile': 1, 'kind': 'setp', 'id': 'b1'}]
    a = [_line_ab(1, 1, CAN), _line_ab(1, 1, CAN_B)]
    b = [_line_ab(1, 1, CAN)]
    assert setp_inputs.two_pass_reference(key, a, b)[('setp', 'b1')]['status'] == 'missing'


def test_the_reference_check_decides_by_kept_share_and_exact_match():
    assert score.reference_check(200, 160, 156)['used'] is True  # 0.975
    assert score.reference_check(200, 160, 155)['used'] is False  # 0.96875 < 0.97
    assert score.reference_check(200, 159, 159)['used'] is False  # 79.5% kept
    assert score.reference_check(200, 0, 0)['used'] is False


def test_public_check_scores_the_agreed_texts_against_the_human_texts():
    result = {
        ('pub', 'a'): {'status': 'agreed', 'text': CAN},
        ('pub', 'b'): {'status': 'agreed', 'text': CAN_B},
        ('pub', 'c'): {'status': 'disagreed', 'text': ''},
        ('setp', 'b1'): {'status': 'agreed', 'text': CAN},
    }
    check = setp_inputs.public_check_counts(result, {'a': CAN, 'b': CAN, 'c': CAN})
    assert check == {'n_public': 3, 'n_kept': 2, 'n_exact': 1}


# ---- detector helpers --------------------------------------------------------------------------------


def test_a_detector_box_is_clamped_to_the_image_and_a_zero_area_box_is_dropped():
    assert detect_setp_plates.clamp_box(-5.2, 3.1, 50.7, 40.0, 100, 60) == (0, 3, 51, 40)
    assert detect_setp_plates.clamp_box(90.0, 10.0, 130.0, 80.0, 100, 60) == (90, 10, 100, 60)
    assert detect_setp_plates.clamp_box(10.2, 10.1, 10.4, 30.0, 100, 60) == (10, 10, 11, 30)
    assert detect_setp_plates.clamp_box(120.0, 10.0, 150.0, 30.0, 100, 60) is None
    assert detect_setp_plates.clamp_box(10.0, 10.0, 10.0, 30.0, 100, 60) is None


def test_box_refs_are_deterministic_and_the_output_folder_and_weights_are_checked(tmp_path):
    assert detect_setp_plates.box_ref(7) == 'b000007'
    with pytest.raises(ValueError, match='refused'):
        detect_setp_plates.check_out_dir(tmp_path / 'x', allowed=tmp_path / 'out')
    detect_setp_plates.check_out_dir(tmp_path / 'out', allowed=tmp_path / 'out')
    weights = tmp_path / 'w.pt'
    weights.write_bytes(b'abc')
    good = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    detect_setp_plates.check_weights(weights, good)
    with pytest.raises(ValueError, match='sha256'):
        detect_setp_plates.check_weights(weights, '0' * 64)


# ---- VLM readers -------------------------------------------------------------------------------------


def test_vlm_output_none_is_an_empty_reading_and_a_canary_is_dropped():
    parse = readers.parse_vlm_text
    assert parse('NONE', 'whole', 2, 10) == ''
    assert parse('none', 'whole', 2, 10) == ''
    assert parse('AB-12 CD', 'whole', 2, 10) == 'AB12CD'
    assert parse(CAN, 'whole', 2, 10) == ''  # 12 characters: outside the plate length
    assert parse('A', 'whole', 2, 10) == ''


def test_vlm_multi_line_output_keeps_the_longest_line_within_the_plate_length():
    parse = readers.parse_vlm_text
    assert parse('ab\nabc-123\nxyz', 'lines', 2, 10) == 'ABC123'
    assert parse(f'{CAN}\nab12', 'lines', 2, 10) == 'AB12'  # too long is dropped, not truncated
    assert parse('abc\nxyz', 'lines', 2, 10) == 'ABC'  # tie: first line
    assert parse(f'{CAN}\nx', 'lines', 2, 10) == ''
    assert parse('', 'lines', 2, 10) == ''


def _vlm(content: str, logprobs: list[float], seen: list[dict]) -> readers.VlmReader:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == '/v1/chat/completions'
        seen.append(json.loads(request.content))
        body = {
            'choices': [
                {
                    'message': {'content': content},
                    'logprobs': {'content': [{'token': 't', 'logprob': lp} for lp in logprobs]},
                }
            ]
        }
        return httpx.Response(200, json=body)

    return readers.VlmReader(
        'http://vlm', 'gemma-4-e4b', httpx.Client(transport=httpx.MockTransport(handler))
    )


def test_the_vlm_reader_sends_one_image_at_temperature_zero_and_keeps_the_lowest_token_probability():
    seen: list[dict] = []
    out = _vlm('ab12', [-0.01, -0.7, -0.1], seen).read(np.zeros((30, 90, 3), np.uint8))
    assert out.text == 'AB12'
    assert out.conf_kind == 'token_min'
    assert out.conf_min == pytest.approx(np.exp(-0.7))
    assert out.char_probs is None
    req = seen[0]
    assert (req['temperature'], req['max_tokens'], req['logprobs']) == (0, 32, True)
    assert req['model'] == 'gemma-4-e4b'
    assert req['chat_template_kwargs'] == {'enable_thinking': False}
    parts = req['messages'][0]['content']
    assert [p['type'] for p in parts].count('image_url') == 1


def test_the_vlm_reader_reports_none_as_no_reading_and_fails_closed_on_an_error():
    assert _vlm('NONE', [-0.1], []).read(np.zeros((30, 90, 3), np.uint8)).text == ''
    client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(500)))
    with pytest.raises(httpx.HTTPStatusError):
        readers.VlmReader('http://vlm', 'gemma-4-e4b', client).read(np.zeros((30, 90, 3), np.uint8))
    with pytest.raises(ValueError, match='unknown'):
        readers.VlmReader('http://vlm', 'nope')


def test_todays_reader_reads_a_batch_one_by_one():
    reader = _stack([_line('ab-12 cd', [0.1, 0.4, 0.9, 0.85], 0.88)])
    outs = reader.read_batch([np.zeros((60, 200, 3), np.uint8)] * 3)
    assert [o.text for o in outs] == ['AB12CD'] * 3


# ---- truth-free block --------------------------------------------------------------------------------


def test_pairwise_agreement_needs_equal_non_empty_text_and_all_agree_needs_every_reader():
    a = [CAN, CAN, '', CAN_B]
    b = [CAN, CAN_B, '', CAN_B]
    c = [CAN, CAN, CAN, CAN_B]
    assert score.agreement_count(a, b) == 2  # the empty pair does not agree
    assert score.agreement_count(a, c) == 3
    assert score.all_agree_count([a, b, c]) == 2


def test_burst_consistency_uses_windows_with_three_frames_and_counts_empty_against():
    windows = [
        [CAN, CAN, CAN],  # all agree, share 1
        [CAN, CAN, CAN_B],  # share 2/3
        [CAN, CAN],  # fewer than 3 frames: not used
        [CAN, CAN, ''],  # empty frame counts against: share 2/3
    ]
    out = score.burst_consistency(windows)
    assert out['n_windows'] == 3
    assert out['mean_share'] == pytest.approx((1 + 2 / 3 + 2 / 3) / 3)
    assert out['all_agree_share'] == pytest.approx(1 / 3)
    assert score.burst_consistency([[CAN, CAN]])['n_windows'] == 0


def test_the_tier_is_not_shown_below_1227_agreed_boxes_whatever_the_reader_does():
    assert score.TIER_MIN_BOXES == 1227
    assert score.tier_status(1226, True) == 'not_shown'
    assert score.tier_status(1227, True) == 'met'
    assert score.tier_status(1227, False) == 'missed'


# ---- the set P aggregate ----------------------------------------------------------------------------


def _setp_fixture():
    boxes: list[dict[str, Any]] = []
    reader_refs = [f'b{i}' for i in range(4)]
    for i, ref in enumerate(reader_refs):
        boxes.append(
            {
                'ref': ref,
                'photo': f'ph{i}',
                'part': 'reader',
                'burst': None,
                'conf': [0.9, 0.7, 0.5, 0.3][i],
            }
            | {'crop_h': 40, 'crop_w': 100}
        )
    vote_refs = [f'v{i}' for i in range(5)]
    for i, ref in enumerate(vote_refs):
        boxes.append(
            {'ref': ref, 'photo': f'pv{i}', 'part': 'vote', 'burst': 'bu0', 'conf': 0.8}
            | {'crop_h': 20 + i * 10, 'crop_w': 60}
        )
    inputs = [{'photo': b['photo'], 'part': b['part'], 'burst': b['burst']} for b in boxes]
    inputs.append({'photo': 'ph_empty', 'part': 'reader', 'burst': None})
    texts: dict[str, str] = {
        'b0': CAN,
        'b1': CAN,
        'b2': CAN_B,
        'b3': CAN,
        'v0': CAN,
        'v1': CAN,
        'v2': CAN,
    }

    def preds(wrong: set[str], conf: float) -> list[dict]:
        return [
            {
                'id': b['ref'],
                'text': CAN_B if b['ref'] in wrong else texts.get(b['ref'], CAN),
                'conf_min': conf,
                'conf_mean': conf,
                'char_probs': None,
                'conf_kind': 'char_min',
            }
            for b in boxes
        ]

    all_preds = {
        'todays': preds({'b0', 'b1'}, 0.9),
        'cct-s-v2-global-model': preds(set(), 0.99),
    }
    reference = dict(texts)
    return inputs, boxes, all_preds, reference


def test_the_set_p_aggregate_scores_the_tier_on_part_reader_and_the_vote_on_part_vote_only():
    inputs, boxes, all_preds, reference = _setp_fixture()
    cuts = {'cct-s-v2-global-model': {'tier_test': {'cut': 0.95}}}
    public = {'n_public': 10, 'n_kept': 9, 'n_exact': 9}
    agg = evaluate.setp_aggregates(inputs, boxes, all_preds, reference, public, cuts)
    score.assert_no_plate_strings(agg)  # numbers and identifiers only
    rd = agg['parts']['reader']
    assert rd['n_agreed'] == 4
    assert rd['readers']['todays']['all']['exact']['k'] == 2
    assert rd['readers']['cct-s-v2-global-model']['all']['exact']['k'] == 4
    assert rd['vs_todays']['cct-s-v2-global-model']['diff'] == pytest.approx(0.5)
    assert rd['tier']['cct-s-v2-global-model']['status'] == 'not_shown'
    assert 'tier' not in agg['parts']['vote']
    assert agg['parts']['vote']['groups_of_3_or_more'] == 1  # the three agreed boxes of CAN
    assert agg['parts']['vote']['vote_measured'] is False  # fewer than 30 groups
    assert agg['reference_check']['used'] is True  # 9 of 10 kept (90%), all exact
    assert agg['detector']['reader']['photos'] == 5
    assert agg['detector']['reader']['photos_with_boxes'] == 4
    assert agg['detector']['vote']['height_bands']['under_16'] == 0
    assert agg['detector']['vote']['height_bands']['16_to_31'] == 2
    assert agg['detector']['vote']['height_bands']['32_up'] == 3


def test_the_set_p_aggregate_without_a_usable_reference_reports_no_truth_based_number():
    inputs, boxes, all_preds, reference = _setp_fixture()
    public = {'n_public': 200, 'n_kept': 100, 'n_exact': 100}
    agg = evaluate.setp_aggregates(inputs, boxes, all_preds, reference, public, {})
    assert agg['reference_check']['used'] is False
    assert 'readers' not in agg['parts']['reader']
    assert agg['parts']['reader']['truth'] == 'not_shown_on_set_p'
    assert agg['parts']['reader']['truth_free']['readers']['todays']['reading_rate']['n'] == 4


def test_the_sensitivity_row_repeats_the_counts_for_boxes_at_confidence_half_or_more():
    inputs, boxes, all_preds, reference = _setp_fixture()
    public = {'n_public': 200, 'n_kept': 190, 'n_exact': 190}
    agg = evaluate.setp_aggregates(inputs, boxes, all_preds, reference, public, {})
    sens = agg['sensitivity_conf_0_5']
    assert sens['detector']['reader']['boxes'] == 3  # confidences 0.9, 0.7 and 0.5 (at the cut)
    assert agg['detector']['reader']['boxes'] == 4


def test_no_tier_cut_is_fitted_for_a_vlm_reader():
    truth = {'a': CAN, 'b': CAN}
    rows = [
        {'id': 'a', 'text': CAN, 'conf_min': 0.9, 'conf_kind': 'char_min'},
        {'id': 'b', 'text': CAN, 'conf_min': 0.8, 'conf_kind': 'char_min'},
    ]
    assert evaluate._dev_cut(rows, truth) == pytest.approx(0.8)
    assert evaluate._dev_cut([r | {'conf_kind': 'token_min'} for r in rows], truth) is None


def test_the_run_output_root_is_the_main_checkouts_even_from_a_worktree_with_its_own_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worktree inside .claude/worktrees may hold a stray artifacts_local of its own; the root is the outermost one."""
    main = tmp_path / 'repo'
    worktree = main / '.claude' / 'worktrees' / 'wt'
    script = worktree / 'scripts' / 'research' / 'identity_text' / 'score.py'
    script.parent.mkdir(parents=True)
    (main / 'artifacts_local').mkdir()
    (worktree / 'artifacts_local').mkdir()
    monkeypatch.setattr(score, '__file__', str(script))
    assert score.run_output_root() == main / 'artifacts_local' / 'research' / 'R7'
