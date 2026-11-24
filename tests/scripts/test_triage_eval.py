"""The triage evaluation: the bar, the stack lookup, the no-truth path, with a fake API."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import library_eval_exclusion as ex, library_eval_triage as tr


if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet
    from pathlib import Path


class FakeApi:
    """Stacks of two photos ``g<i>a`` / ``g<i>b``; the product's top is ``a`` except where ``flip``."""

    def __init__(
        self,
        n: int,
        flip: AbstractSet[int] = frozenset(),
        unstacked: AbstractSet[int] = frozenset(),
        page: int = 7,
    ) -> None:
        self.n, self.flip, self.unstacked, self.page = n, flip, unstacked, page
        self.stack_ids = [f'S{i}' for i in range(n) if i not in unstacked]

    def get(self, path: str, **params: Any) -> Any:
        if path == '/library/stacks':
            start = int(params.get('cursor') or 0)
            chunk = self.stack_ids[start : start + self.page]
            nxt = str(start + self.page) if start + self.page < len(self.stack_ids) else None
            return {'stacks': [{'group_id': g} for g in chunk], 'next_cursor': nxt}
        if path.startswith('/library/stacks/'):
            i = int(path.rsplit('S', 1)[1])
            top = f'g{i}b' if i in self.flip else f'g{i}a'
            return {
                'top_image_id': top,
                'members': [{'image_id': f'g{i}a'}, {'image_id': f'g{i}b'}],
            }
        return {'file_name': path.rsplit('/', 1)[1] + '.jpg'}


def _truth(path: Path, n: int, best_b: AbstractSet[int] = frozenset()) -> Path:
    lines = [
        {
            'photos': [f'g{i}a.jpg', f'g{i}b.jpg'],
            'best': f'g{i}b.jpg' if i in best_b else f'g{i}a.jpg',
        }
        for i in range(n)
    ]
    path.write_text('\n'.join(json.dumps(x) for x in lines))
    return path


def test_the_registered_bar() -> None:
    assert (tr.TOP_AGREEMENT, tr.TOP_AGREEMENT_LOWER, tr.MIN_SERIES) == (0.60, 0.56, 500)


def test_no_truth_prints_not_measured_and_does_not_fail(capsys: Any) -> None:
    assert tr.main(['--project', 'p']) == 0
    assert 'not measured (no truth set)' in capsys.readouterr().out


def test_agreement_is_counted_over_the_stacks_the_product_made(tmp_path: Path) -> None:
    n = 600
    truth = tr.read_truth(_truth(tmp_path / 't.jsonl', n, best_b=set(range(100))))
    api = FakeApi(n, flip=set(range(60)), unstacked={500, 501})
    found = tr.index_stacks(api, 10_000, {p for g in truth for p in g['photos']})
    row = tr.score(truth, found)
    assert row['groups_not_stacked'] == 2
    # top is b in stacks 0-59 (agrees with truth b); stacks 60-99 top a vs truth b: miss
    assert row['k'] == 600 - 40 - 2
    assert row['n'] == 600
    assert row['verdict'] == 'pass'


def test_a_low_agreement_fails_and_a_small_sample_stops(tmp_path: Path) -> None:
    truth = tr.read_truth(_truth(tmp_path / 't.jsonl', 600, best_b=set(range(300))))
    found = tr.index_stacks(FakeApi(600), 10_000, {p for g in truth for p in g['photos']})
    assert tr.score(truth, found)['verdict'] == 'fail'
    small = tr.read_truth(_truth(tmp_path / 's.jsonl', 10))
    found = tr.index_stacks(FakeApi(10), 10_000, {p for g in small for p in g['photos']})
    assert tr.score(small, found)['verdict'] == 'too_few'
    assert tr.exit_code([tr.score(small, found)]) == ex.EXIT_TOO_FEW


def test_the_stack_walk_is_bounded() -> None:
    assert len(tr.stack_ids(FakeApi(100), 20)) == 20


def test_a_best_photo_outside_its_group_is_refused(tmp_path: Path) -> None:
    bad = tmp_path / 'b.jsonl'
    bad.write_text(json.dumps({'photos': ['a.jpg'], 'best': 'z.jpg'}))
    with pytest.raises(SystemExit, match='best photo'):
        tr.read_truth(bad)
