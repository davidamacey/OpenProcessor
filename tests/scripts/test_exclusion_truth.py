"""The truth file of the exclusion evaluation: what it accepts and every way it is refused."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import exclusion_truth as et


if TYPE_CHECKING:
    from pathlib import Path


PHOTOS = [
    {'file': 'a.jpg', 'identity': 'Ana', 'excluded': True},
    {'file': 'b.jpg', 'identity': 'Ana', 'excluded': True},
    {'file': 'c.jpg', 'identity': 'Ana', 'excluded': True},
    {'file': 'k.jpg', 'identity': 'Kay', 'excluded': False},
]


def _size(_name: str) -> tuple[int, int]:
    return (1000, 500)


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text('\n'.join(json.dumps(r) for r in rows))
    return path


GOOD: list[dict[str, Any]] = [
    {'file': 'a.jpg', 'status': 'face', 'box': [0.1, 0.2, 0.2, 0.6], 'det_score': 0.9},
    {'file': 'b.jpg', 'status': 'present_no_face'},
    {'file': 'c.jpg', 'status': 'absent'},
    {'file': 'k.jpg', 'status': 'kept', 'excluded_present': ['Ana']},
]


def test_a_complete_file_is_read_with_the_side_of_the_identity_face_in_px(tmp_path: Path) -> None:
    truth = et.load_truth(_write(tmp_path / 't.jsonl', GOOD), PHOTOS, _size)
    assert truth['a.jpg'].status == et.FACE
    assert truth['a.jpg'].side_px == pytest.approx(200.0)  # the longest side: 0.4 of 500 px
    assert truth['a.jpg'].det_score == 0.9
    assert truth['b.jpg'].box is None
    assert truth['k.jpg'].excluded_present == frozenset({'Ana'})


def test_a_kept_photo_may_be_not_judged(tmp_path: Path) -> None:
    rows = [*GOOD[:3], {'file': 'k.jpg', 'status': 'kept', 'excluded_present': None}]
    truth = et.load_truth(_write(tmp_path / 't.jsonl', rows), PHOTOS, _size)
    assert truth['k.jpg'].excluded_present is None


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'a.jpg': {**GOOD[0], 'box': [0.5, 0.2, 1.2, 0.6]}}, 'inside'),
        ({'a.jpg': {'file': 'a.jpg', 'status': 'face'}}, 'needs a box'),
        ({'a.jpg': {k: v for k, v in GOOD[0].items() if k != 'det_score'}}, 'det_score'),
        ({'a.jpg': {**GOOD[0], 'det_score': 1.5}}, 'det_score'),
        ({'a.jpg': {'file': 'a.jpg', 'status': 'kept'}}, 'status must be'),
        ({'k.jpg': {'file': 'k.jpg', 'status': 'absent'}}, 'kept identity'),
        (
            {'k.jpg': {'file': 'k.jpg', 'status': 'kept', 'excluded_present': ['Nobody']}},
            'not excluded',
        ),
        ({'z.jpg': {'file': 'z.jpg', 'status': 'absent'}}, 'not in the manifest'),
    ],
)
def test_a_wrong_line_is_refused(tmp_path: Path, change: dict[str, Any], message: str) -> None:
    rows: list[dict[str, Any]] = [change.get(r['file'], r) for r in GOOD] + [
        r for k, r in change.items() if k not in {g['file'] for g in GOOD}
    ]
    with pytest.raises(et.TruthError) as bad:
        et.load_truth(_write(tmp_path / 't.jsonl', rows), PHOTOS, _size)
    assert message in bad.value.sentence()


def test_a_photo_labelled_twice_or_not_at_all_is_refused(tmp_path: Path) -> None:
    twice = _write(tmp_path / 'twice.jsonl', [*GOOD, GOOD[0]])
    with pytest.raises(et.TruthError, match='labelled twice'):
        et.load_truth(twice, PHOTOS, _size)
    missing = _write(tmp_path / 'missing.jsonl', GOOD[1:])
    with pytest.raises(et.TruthError, match=r'a\.jpg has no line'):
        et.load_truth(missing, PHOTOS, _size)


def test_a_line_that_is_not_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / 't.jsonl'
    path.write_text('{"file": \n')
    with pytest.raises(et.TruthError, match='line 1 is not JSON'):
        et.load_truth(path, PHOTOS, _size)


def test_a_pick_is_resolved_only_with_the_candidates() -> None:
    rows: list[dict[str, Any]] = [{'file': 'a.jpg', 'status': 'face', 'pick': 2}, *GOOD[1:]]
    boxes = {'a.jpg': [((0.0, 0.0, 0.1, 0.1), 0.5), ((0.3, 0.3, 0.5, 0.6), 0.88)]}
    truth, final, problems = et.check(rows, PHOTOS, _size, boxes)
    assert problems == []
    assert final[0] == {
        'file': 'a.jpg',
        'status': 'face',
        'box': [0.3, 0.3, 0.5, 0.6],
        'det_score': 0.88,
    }
    assert truth['a.jpg'].det_score == 0.88
    _, _, unresolved = et.check(rows, PHOTOS, _size)
    assert any('needs a box' in p for p in unresolved)
    _, _, out_of_range = et.check([{**rows[0], 'pick': 9}, *rows[1:]], PHOTOS, _size, boxes)
    assert any('needs a box' in p for p in out_of_range)


def test_a_box_without_a_score_takes_the_score_of_the_face_it_overlaps() -> None:
    rows: list[dict[str, Any]] = [
        {'file': 'a.jpg', 'status': 'face', 'box': [0.31, 0.3, 0.5, 0.6]},
        *GOOD[1:],
    ]
    boxes = {'a.jpg': [((0.0, 0.0, 0.1, 0.1), 0.5), ((0.3, 0.3, 0.5, 0.6), 0.88)]}
    assert et.check(rows, PHOTOS, _size, boxes)[0]['a.jpg'].det_score == 0.88
    far = {'a.jpg': [((0.8, 0.8, 0.9, 0.9), 0.9)]}
    assert any('det_score' in p for p in et.check(rows, PHOTOS, _size, far)[2])


def test_the_size_follows_the_exif_orientation(tmp_path: Path) -> None:
    from PIL import Image

    image = Image.new('RGB', (40, 20))
    exif = Image.Exif()
    exif[0x0112] = 6
    path = tmp_path / 'i.jpg'
    image.save(path, exif=exif)
    assert et.oriented_size(path) == (20, 40)
