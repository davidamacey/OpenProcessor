"""The ranking evaluation kit (lane L-M5): the scripted tastes are the same for the same seed, and the verdict rows
hold for a passing and a failing fake."""

from __future__ import annotations

import random
from typing import Any

import pytest

from scripts.bench import _eval_api as ea, library_eval_ranking as ev


def library(n: int = 200) -> list[ev.Memory]:
    rnd = random.Random(7)
    kinds = ['trip', 'event', 'person', 'holiday', 'period', 'on_this_day']
    return [
        ev.Memory(
            f'm{i:04d}',
            kinds[i % len(kinds)],
            1,
            {
                'size': rnd.uniform(0, 3),
                'people': rnd.uniform(0, 3),
                'novelty': rnd.uniform(0, 1),
                'occasion': float(i % 6 in {3, 5}),
                'quality': rnd.uniform(0, 1),
                'anniversary': 0.0,
            },
        )
        for i in range(n)
    ]


@pytest.mark.parametrize('taste', ev.TASTES)
def test_a_taste_decides_the_same_memories_the_same_way_for_the_same_seed(taste: str) -> None:
    memories = library()
    first = ev.choices(taste, memories, 3)
    again = ev.choices(taste, list(reversed(memories)), 3)
    assert [(m.memory_id, s) for m, s in first] == [(m.memory_id, s) for m, s in again]
    assert len(first) == ev.DECISIONS
    assert [(m.memory_id, s) for m, s in first] != [
        (m.memory_id, s) for m, s in ev.choices(taste, memories, 4)
    ]


def test_each_taste_follows_its_own_rule_apart_from_the_flipped_tenth() -> None:
    memories = library()
    rules: dict[str, Any] = {
        'trips_and_people': lambda m: m.kind in {'trip', 'person'},
        'occasions': lambda m: m.terms['occasion'] > 0,
    }
    for taste, rule in rules.items():
        made = ev.choices(taste, memories, 1)
        wrong = sum(saved != rule(m) for m, saved in made)
        assert 0 < wrong <= len(made) * 0.25, (taste, wrong)
    quality = ev.choices('quality', memories, 1)
    cut = sorted((m.terms['quality'] for m, _s in quality), reverse=True)[len(quality) // 2]
    wrong = sum(saved != (m.terms['quality'] >= cut) for m, saved in quality)
    assert 0 < wrong <= len(quality) * 0.25
    coin = [s for _m, s in ev.choices('coin', memories, 1)]
    assert 30 < sum(coin) < 90


def test_the_registered_bars_name_the_four_tastes() -> None:
    assert ev.TASTES == ('trips_and_people', 'occasions', 'quality', 'coin')
    assert ev.MIN_GAIN_GATE == 0.05


def status(state: str, default: float | None, fitted: float | None) -> dict[str, Any]:
    return {'state': state, 'auc_default': default, 'auc_fitted': fitted, 'n_decisions': 120}


DECIDED = [True, False] * 60


def test_an_offered_taste_with_a_gain_of_five_points_passes() -> None:
    row = ev.verdict_row('occasions', status('offered', 0.60, 0.66), DECIDED)
    assert row['verdict'] == 'pass'
    assert row['gain'] == pytest.approx(0.06)
    low, high = row['interval95']
    assert 0 < low < 0.66 < high < 1


def test_a_taste_offered_with_a_gain_under_the_gate_fails_though_the_product_would_offer_it() -> (
    None
):
    row = ev.verdict_row('quality', status('offered', 0.60, 0.64), DECIDED)
    assert row['verdict'] == 'fail'


def test_a_taste_that_is_not_offered_fails() -> None:
    assert ev.verdict_row('quality', status('no_gain', 0.6, 0.6), DECIDED)['verdict'] == 'fail'
    assert (
        ev.verdict_row('occasions', status('not_enough', None, None), DECIDED)['verdict'] == 'fail'
    )


def test_the_coin_passes_only_when_it_is_not_offered() -> None:
    assert ev.verdict_row('coin', status('no_gain', 0.5, 0.5), DECIDED)['verdict'] == 'pass'
    assert ev.verdict_row('coin', status('offered', 0.5, 0.7), DECIDED)['verdict'] == 'fail'


def test_the_exit_code_is_zero_for_passing_rows_and_one_for_a_failing_one() -> None:
    rows = [ev.verdict_row('coin', status('no_gain', 0.5, 0.5), DECIDED)]
    assert ea.exit_code(rows) == 0
    rows.append(ev.verdict_row('quality', status('no_gain', 0.5, 0.5), DECIDED))
    assert ea.exit_code(rows) == ea.EXIT_BARS_MISSED


def test_the_interval_narrows_with_more_choices_and_is_open_for_an_empty_class() -> None:
    narrow = ev.hanley_mcneil(0.8, 200, 200)
    wide = ev.hanley_mcneil(0.8, 10, 10)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]
    assert ev.hanley_mcneil(0.8, 0, 10) == (0.0, 1.0)


def test_the_held_out_classes_are_those_of_the_newest_fifth() -> None:
    decided = [True] * 80 + [False] * 20 + [True] * 20
    assert ev.held_out_classes(decided) == (20, 4)


class Fake:
    """An API that serves ``memories`` and answers the fit with a status that depends on the taste's saves."""

    def __init__(self, memories: list[ev.Memory], status_row: dict[str, Any]) -> None:
        self.memories = memories
        self.status_row = status_row
        self.calls: list[tuple[str, str, Any]] = []
        self.revisions: dict[str, int] = {}

    def get(self, path: str, **params: Any) -> Any:
        self.calls.append(('GET', path, params))
        if path == ev.RANKING:
            return self.status_row
        if path.startswith('/jobs/'):
            return {'status': 'completed'}
        return {}

    def post(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append(('POST', path, body))
        return {'id': 'job-1'}

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        self.calls.append(('PATCH', path, body))
        revision = self.revisions.get(path, 1) + 1
        self.revisions[path] = revision
        return {'revision': revision}


def test_a_run_decides_fits_reads_and_puts_every_state_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ea, 'wait_job', lambda *_a, **_k: 'completed')
    memories = library()
    api = Fake(memories, status('offered', 0.6, 0.7))
    row = ev.run_taste(api, 'occasions', memories, 0)
    assert row['verdict'] == 'pass'
    patches = [c for c in api.calls if c[0] == 'PATCH']
    decided = [c for c in patches if c[2].get('state') in {'saved', 'dismissed'}]
    restored = [c for c in patches if c[2].get('state') == 'suggested']
    assert len(decided) == len(restored) == ev.DECISIONS
    assert all(c[2]['expected_revision'] == 2 for c in restored)
    assert patches[-1][1:] == (ev.RANKING, {'state': 'off', 'reset': True})
    assert ('POST', f'{ev.RANKING}/fit', {}) in api.calls
