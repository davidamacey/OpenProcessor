"""The shot-similarity report (M4): cosines between the shots of each memory, read through the search route."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import library_eval_shot_similarity as ss


if TYPE_CHECKING:
    from pathlib import Path


COSINE = {('a', 'b'): 0.9, ('a', 'c'): 0.7, ('b', 'c'): 0.8}


class FakeApi:
    """Two memories; memory m1 has shots a, b, c; the search serves a pair only above a floor of 0.75."""

    def __init__(self) -> None:
        self.searches: list[dict[str, Any]] = []

    def get(self, path: str, **params: Any) -> Any:
        if path == '/library/meanings/status':
            return {'state': 'on', 'model': 'mobileclip2_s2@2'}
        if path == '/library/memories':
            return {
                'memories': [
                    {'memory_id': 'm1', 'period_start': '2026-01-01', 'period_end': '2026-01-02'},
                    {'memory_id': 'm2', 'period_start': '2026-02-01', 'period_end': '2026-02-02'},
                ],
                'next_cursor': None,
            }
        if path == '/library/memories/m1':
            photos = [{'image_id': i} for i in 'abc']
            return {'chapters': [{'photos': photos[:2]}, {'photos': photos[2:]}]}
        if path == '/library/memories/m2':
            return {'chapters': [{'photos': [{'image_id': 'z'}]}]}
        assert path == '/library/search'
        self.searches.append(params)
        me = params['example_image_id']
        hits = [
            {'image_id': other, 'score': c}
            for (x, y), c in COSINE.items()
            for other in ((y,) if x == me else (x,) if y == me else ())
            if c >= 0.75
        ]
        return {'photos': hits, 'next_cursor': None}


def test_pair_cosines_and_unserved() -> None:
    api = FakeApi()
    pairs = ss.memory_pairs(api, ['a', 'b', 'c'], '2026-01-01', '2026-01-02', max_shots=10)
    assert sorted(pairs.served) == [0.8, 0.9]
    assert pairs.unserved == 1
    assert api.searches[0]['taken_from'] == '2026-01-01'


def test_summary_median_and_p90() -> None:
    s = ss.summarise([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    assert s['median'] == pytest.approx(0.55)
    assert s['p90'] == pytest.approx(0.91)
    assert ss.summarise([]) == {'n': 0, 'median': None, 'p90': None}


def test_max_shots_bounds_the_searches() -> None:
    api = FakeApi()
    ss.memory_pairs(api, ['a', 'b', 'c'], 'x', 'y', max_shots=2)
    assert len(api.searches) == 1  # only a and b are looked at, a's search covers the pair


def test_main_reports_and_exits_zero(tmp_path: Path) -> None:
    out = tmp_path / 'r.json'
    assert ss.main(['--project', 'p', '--out', str(out)], api=FakeApi()) == 0
    rep = json.loads(out.read_text())
    assert rep['encoder'] == 'mobileclip2_s2@2'
    assert rep['memories'] == 2
    assert rep['memories_with_pairs'] == 1
    assert rep['pairs']['n'] == 2
    assert rep['unserved_pairs'] == 1


def test_main_exits_nonzero_on_api_failure() -> None:
    class Down(FakeApi):
        def get(self, path: str, **params: Any) -> Any:
            raise httpx.ConnectError('down')

    assert ss.main(['--project', 'p'], api=Down()) == ss.EXIT_API
