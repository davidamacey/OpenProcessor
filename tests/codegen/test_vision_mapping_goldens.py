"""vision_mapping_goldens.py: the product's answers to made-up engine tensors, and the edge cases
those files must keep."""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any

import pytest
import vision_mapping_goldens as gen


if TYPE_CHECKING:
    from pathlib import Path


def _cases(name: str) -> dict[str, dict[str, Any]]:
    document = json.loads((gen.OUT / name).read_text(encoding='utf-8'))
    return {case['name']: case for case in document['cases']}


def _data(case: dict[str, Any], name: str) -> list[Any]:
    (found,) = [t for t in case['tensors'] if t['name'] == name]
    return list(found['data'])


def test_the_committed_files_are_what_the_generator_renders() -> None:
    assert {p.name for p in gen.OUT.glob('*.json')} == set(gen.FILES)
    assert gen.main(['--check']) == 0


@pytest.mark.parametrize(
    ('name', 'old', 'new'),
    [
        ('detect.json', '"data": [1920, 1080]', '"data": [1921, 1080]'),
        ('faces.json', '"num_faces": 9', '"num_faces": 8'),
    ],
)
def test_one_changed_number_fails_the_check(tmp_path: Path, name: str, old: str, new: str) -> None:
    copy = shutil.copytree(gen.OUT, tmp_path / 'mapping')
    text = (copy / name).read_text(encoding='utf-8')
    assert old in text
    (copy / name).write_text(text.replace(old, new, 1), encoding='utf-8')
    assert gen.main(['--check', '--out', str(copy)]) == 1


def test_a_file_nothing_renders_fails_the_check(tmp_path: Path) -> None:
    copy = shutil.copytree(gen.OUT, tmp_path / 'mapping')
    (copy / 'old.json').write_text('{}\n', encoding='utf-8')
    assert gen.main(['--check', '--out', str(copy)]) == 1


def test_the_faces_keep_every_edge_case() -> None:
    case = _cases('faces.json')['edges_and_refusals']
    given = len(_data(case, 'face_scores'))
    boxes = _data(case, 'face_boxes')
    answered, embedded = case['without_vectors'], case['with_vectors']
    width, height = _data(case, 'size')
    assert min(boxes) < 0  # over the edge
    assert answered['num_faces'] == given - 2  # the two of no area are dropped
    assert embedded['num_faces'] == answered['num_faces'] - 1  # the one without a vector
    assert any(v < 0 or v > 1 for marks in answered['face_landmarks'] for v in marks)
    under_two_pixels = [
        sharpness
        for (x1, y1, x2, y2), sharpness in zip(
            answered['face_boxes'], answered['face_sharpness'], strict=True
        )
        if (x2 - x1) * width < 2 and (y2 - y1) * height < 2
    ]
    assert under_two_pixels == [0.0]
    sharp = [s for s in answered['face_sharpness'] if s]
    assert len(set(sharp)) == len(sharp)  # a sharpness read from another row would show
    assert all(len(v) == 512 for v in embedded['face_embeddings'])


def test_the_faces_keep_the_empty_and_the_unjudged_cases() -> None:
    cases = _cases('faces.json')
    assert cases['no_faces']['with_vectors']['num_faces'] == 0
    only = cases['no_face_can_be_embedded']
    assert (only['with_vectors']['num_faces'], only['without_vectors']['num_faces']) == (0, 1)
    judged = cases['expressions_judged_or_not']
    assert None in _data(judged, 'face_expressions')
    assert None in judged['without_vectors']['face_smile']


def test_the_detections_keep_padding_and_clamping() -> None:
    cases = _cases('detect.json')
    pads = [_data(c, 'letterbox')[1:] for c in cases.values()]
    assert any(w > 0 for w, _h in pads)
    assert any(h > 0 for _w, h in pads)
    boxes = cases['landscape_with_top_and_bottom_padding']['answer']['detections']
    assert any(b['y1'] == b['y2'] for b in boxes)  # wholly inside the padding
    assert any(b['x2'] == 1.0 and b['y2'] == 1.0 for b in boxes)
    assert cases['nothing_found']['answer']['detections'] == []
    scores = [_data(c, 'det_scores') for c in cases.values()]
    assert all(s == sorted(s, reverse=True) for s in scores)


def test_the_text_floors_keep_and_drop_at_the_boundary() -> None:
    case = _cases('text.json')['lines_at_and_around_the_floors']
    assert case['floors'] == {'min_det_score': 0.5, 'min_rec_score': 0.8}
    kept = case['at_floors']['texts']
    assert 'café № 5' in kept  # both scores exactly at the floors
    assert {'det too low', 'rec too low'} == set(case['all_lines']['texts']) - set(kept)
    assert '' in kept


def test_a_vector_of_no_length_and_one_with_nan_stay_zero() -> None:
    cases = _cases('vectors.json')
    assert [0.0] * 4 in cases['plain_zero_and_unit_rows']['answer']
    assert cases['a_row_that_holds_nan_is_a_zero_row']['answer'][0] == [0.0] * 3


def test_the_plate_readings_keep_what_is_and_what_is_no_plate() -> None:
    document = json.loads((gen.OUT / 'plate_text.json').read_text(encoding='utf-8'))
    text = {(c['reading'], c['confidence']): c['text'] for c in document['cases']}
    assert text['7abc123', 0.97] == '7ABC123'
    assert text['AB-12 CD', 0.8] == 'AB12CD'
    # the floor and both ends of the length are kept, a step past each is not
    assert (text['XK42', 0.6], text['XK42', 0.5999]) == ('XK42', '')
    assert (text['A1', 0.99], text['A', 0.99]) == ('A1', '')
    assert (text['AB12345678', 0.99], text['AB123456789', 0.99]) == ('AB12345678', '')
    # a run, a word for no reading and the start of a placeholder
    assert {text[word, 0.99] for word in ('999', '12345', 'CBA', 'UNKNOWN', 'NO PLATE', 'NOP')} == {
        ''
    }
    assert text['99', 0.99] == '99'
