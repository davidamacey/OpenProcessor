"""Run RQ9 plumbing (scripts/research/text_area): the rule, the fit on tune, the scoring, the dry run.

Small hand-made rows prove the plumbing only; no quality claim rests on them.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from scripts.research.text_area import score


if TYPE_CHECKING:
    from pathlib import Path


def test_photo_without_text_line_has_area_zero_and_is_never_kept_out() -> None:
    area = score.area_of(keys=[1, 2, 3], found={2: 0.4})
    assert area.tolist() == [0.0, 0.4, 0.0]
    best = np.array([0.9, 0.9, 0.9])
    for a in (0.0, 0.1):  # even a cut of zero keeps nothing out without text
        assert not score.rule_hits(area, best, a, None)[0]
        assert not score.rule_hits(area, best, a, -1.0)[2]
    assert score.rule_hits(area, best, 0.1, 0.5).tolist() == [False, True, False]


def test_phrase_cut_narrows_the_area_rule() -> None:
    area = np.array([0.5, 0.5])
    best = np.array([0.1, 0.4])
    assert score.rule_hits(area, best, 0.2, None).tolist() == [True, True]
    assert score.rule_hits(area, best, 0.2, 0.3).tolist() == [False, True]


def _tune() -> score.Half:
    # 10 utility photos with text, 90 ordinary ones, 2 of them with text; nothing kept out today
    area = np.zeros(100)
    area[:10] = 0.3
    area[10:12] = 0.3
    best = np.zeros(100)
    best[:10] = 0.5
    best[10:12] = 0.1
    return score.Half(area=area, best=best, utility=np.arange(100) < 10, today=np.zeros(100, bool))


def test_fit_respects_the_cost_limit_and_takes_the_recall() -> None:
    t = _tune()
    alone = score.fit_cuts(**t, max_extra=0.0, with_phrase=False)
    assert (
        alone is None
    )  # area alone lets two ordinary photos in: no cut meets a zero limit with recall
    both = score.fit_cuts(**t, max_extra=0.0, with_phrase=True)
    assert both is not None
    assert both.s_low is not None
    assert both.a == pytest.approx(0.3)
    assert 0.1 < both.s_low <= 0.5
    loose = score.fit_cuts(**t, max_extra=0.05, with_phrase=False)
    assert loose is not None
    assert loose.a == pytest.approx(0.3)


def test_cut_fitted_on_tune_is_applied_unchanged_to_held_out() -> None:
    tune = _tune()
    cuts = score.fit_cuts(**tune, max_extra=0.0, with_phrase=True)
    assert cuts is not None
    # a held-out set whose ordinary photos would favour other cuts: the fitted ones are used as they are
    held = score.Half(
        area=np.array([0.3, 0.3, 0.25, 0.0]),
        best=np.array([0.5, 0.2, 0.9, 0.9]),
        utility=np.array([True, False, True, True]),
        today=np.zeros(4, bool),
    )
    block = score.measure_arm(
        score.rule_hits(held['area'], held['best'], cuts.a, cuts.s_low),
        held['today'],
        held['utility'],
    )
    assert block['recall']['k'] == 1
    assert block['recall']['n'] == 3
    assert block['extra_ordinary']['k'] == 0
    seen: list[tuple[float, float | None]] = []
    real = score.rule_hits

    def spy(area, best, a, s):
        seen.append((a, s))
        return real(area, best, a, s)

    report = score.evaluate(
        tune=tune, held=held, phrase_cut=None, max_extra=0.0, gain=0.05, hits=spy
    )
    assert report['arms']['area_phrase']['cuts'] == {'a': cuts.a, 's_low': cuts.s_low}
    assert (cuts.a, cuts.s_low) in seen
    assert report['arms']['area_phrase']['held']['rule'] == 'fitted on tune, applied unchanged'


def test_wilson_interval_and_bar() -> None:
    held = score.Half(
        area=np.array([0.3] * 20 + [0.0] * 200),
        best=np.array([0.5] * 20 + [0.0] * 200),
        utility=np.array([True] * 20 + [False] * 200),
        today=np.array([True] * 10 + [False] * 210),
    )
    report = score.evaluate(tune=held, held=held, phrase_cut=None, max_extra=0.005, gain=0.05)
    arm = report['arms']['area']['held']
    assert arm['recall']['k'] == 20
    assert arm['today_recall']['k'] == 10
    assert arm['extra_ordinary']['k'] == 0
    assert arm['extra_ordinary']['n'] == 200
    assert arm['extra_ordinary']['high95'] > 0  # Wilson upper bound is reported even at zero
    assert arm['bar']['met'] is True


def test_dry_run_counts_per_kind(tmp_path: Path) -> None:
    rows = [
        {'image_id': 'a', 'file': 'x', 'set': 'coco', 'classes': []},
        {'image_id': 'b', 'file': 'y', 'set': 'coco', 'classes': []},
        {'image_id': 'c', 'file': 'z', 'set': 'utility', 'classes': ['document']},
        {'image_id': 'd', 'file': 'w', 'set': 'utility', 'classes': ['receipt', 'document']},
    ]
    path = tmp_path / 't.json'
    path.write_text(json.dumps({'schema': 'utility-truth/1', 'photos': rows}))
    counts = score.dry_run(path)
    assert counts['photos'] == 4
    assert counts['utility'] == 2
    assert counts['ordinary'] == 2
    assert counts['by_class'] == {'document': 2, 'receipt': 1}
    assert counts['tune']['photos'] + counts['held']['photos'] == 4
