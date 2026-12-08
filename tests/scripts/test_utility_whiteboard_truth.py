"""Verified whiteboard ground truth: a vision check can drop the label noise of the public Whiteboard class."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import library_eval_utility as lu, utility_rule as ur


if TYPE_CHECKING:
    from pathlib import Path


def _photos() -> list[ur.Photo]:
    return [
        ur.Photo('w1', 'w1.jpg', 'utility', frozenset({'whiteboard'})),
        ur.Photo('w2', 'w2.jpg', 'utility', frozenset({'whiteboard'})),
        ur.Photo('wd', 'wd.jpg', 'utility', frozenset({'whiteboard', 'document'})),
        ur.Photo('s1', 's1.jpg', 'utility', frozenset({'screenshot'})),
        ur.Photo('c1', 'c1.jpg', 'coco', frozenset()),
    ]


def test_an_unverified_whiteboard_is_dropped_from_the_evaluation() -> None:
    kept, summary = lu.apply_verified_whiteboards(_photos(), {'w1.jpg'}, 'drop')
    by_id = {p.image_id: p for p in kept}
    assert 'w2' not in by_id
    assert by_id['w1'].classes == {'whiteboard'}
    assert by_id['wd'].classes == {'document'}  # only the whiteboard label is noise
    assert by_id['s1'].classes == {'screenshot'}
    assert summary == {'labelled': 3, 'verified': 1, 'unverified': 2, 'policy': 'drop'}


def test_an_unverified_whiteboard_can_count_as_a_negative_photo() -> None:
    kept, summary = lu.apply_verified_whiteboards(_photos(), {'w1.jpg'}, 'negative')
    by_id = {p.image_id: p for p in kept}
    assert by_id['w2'].classes == frozenset()
    assert len(kept) == len(_photos())
    assert summary['policy'] == 'negative'


def test_a_verified_file_that_names_a_photo_that_is_not_a_labelled_whiteboard_is_refused() -> None:
    with pytest.raises(lu.EvalInputError, match=r's1\.jpg'):
        lu.apply_verified_whiteboards(_photos(), {'s1.jpg'}, 'drop')
    with pytest.raises(lu.EvalInputError, match=r'typo\.jpg'):
        lu.apply_verified_whiteboards(_photos(), {'typo.jpg'}, 'drop')


def test_load_verified_reads_a_json_list_of_files(tmp_path: Path) -> None:
    path = tmp_path / 'v.json'
    path.write_text(json.dumps(['a.jpg', 'b.jpg']))
    assert lu.load_verified(path) == {'a.jpg', 'b.jpg'}
    path.write_text(json.dumps({'a.jpg': True}))
    with pytest.raises(lu.EvalInputError, match='list'):
        lu.load_verified(path)


class _Api:
    def get(self, path: str, **params: Any) -> Any:
        scores = {'a': {'u0': 0.3, 'n0': 0.2}}[params['q']]
        return {
            'photos': [{'image_id': i, 'score': s} for i, s in scores.items()],
            'next_cursor': None,
        }


def test_the_score_command_applies_the_verified_file_and_reports_it(tmp_path: Path) -> None:
    photos = [
        ur.Photo('u0', 'u0.jpg', 'utility', frozenset({'whiteboard'})),
        ur.Photo('u1', 'u1.jpg', 'utility', frozenset({'whiteboard'})),
        ur.Photo('n0', 'n0.jpg', 'coco', frozenset()),
    ]
    lu.write_truth(tmp_path / 't.json', photos)
    (tmp_path / 'v.json').write_text(json.dumps(['u0.jpg']))
    (tmp_path / 'p.json').write_text(json.dumps({'meanings': {'whiteboard': {'phrases': ['a']}}}))
    code = lu.main(
        [
            'score',
            '--project',
            'x',
            '--truth',
            str(tmp_path / 't.json'),
            '--profile',
            f'c={tmp_path / "p.json"}',
            '--whiteboard-verified',
            str(tmp_path / 'v.json'),
            '--out',
            str(tmp_path / 'r.json'),
        ],
        api=_Api(),
    )
    assert code == 0
    report = json.loads((tmp_path / 'r.json').read_text())
    assert report['whiteboard_truth'] == {
        'labelled': 2,
        'verified': 1,
        'unverified': 1,
        'policy': 'drop',
    }
    assert report['split']['tuning']['n'] + report['split']['heldout']['n'] == 2  # u1 is gone
