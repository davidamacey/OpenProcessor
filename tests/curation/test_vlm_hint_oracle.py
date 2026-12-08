"""Offline scoring of the detector-hint on/off comparison (#61 item 2)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest


_PATH = Path(__file__).resolve().parents[2] / 'scripts/curation/bakeoff/vlm_hint_oracle.py'

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_spec = importlib.util.spec_from_file_location('vlm_hint_oracle', _PATH)
assert _spec is not None
assert _spec.loader is not None
oracle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oracle)


def _rec(truth: str, answer: str) -> dict[str, str]:
    return {'truth': truth, 'answer': answer}


def test_score_counts_unanswered_as_wrong_overall_only() -> None:
    s = oracle.score([_rec('a', 'a'), _rec('b', 'x'), _rec('c', '')])
    assert s['n'] == 3
    assert s['answered'] == 2
    assert s['overall_accuracy'] == pytest.approx(1 / 3)
    assert s['answered_accuracy'] == pytest.approx(1 / 2)


def test_compare_reports_the_delta_over_shared_crops() -> None:
    off = {'1': _rec('a', ''), '2': _rec('b', 'b'), '3': _rec('c', 'x')}
    on = {'1': _rec('a', 'a'), '2': _rec('b', 'b'), '9': _rec('z', 'z')}
    r = oracle.compare(off, on)
    assert r['off']['n'] == r['on']['n'] == 2
    assert r['overall_accuracy_delta'] == pytest.approx(0.5)
    assert r['dropped_not_in_both'] == 2


def test_compare_refuses_disjoint_or_inconsistent_oracles() -> None:
    with pytest.raises(ValueError, match='share no crop'):
        oracle.compare({'1': _rec('a', 'a')}, {'2': _rec('a', 'a')})
    with pytest.raises(ValueError, match='oracle names differ'):
        oracle.compare({'1': _rec('a', 'a')}, {'1': _rec('b', 'a')})


def test_load_records_round_trip(tmp_path: Path) -> None:
    f = tmp_path / 'r.jsonl'
    f.write_text(json.dumps({'crop_id': 'c1', 'truth': 'a', 'answer': None}) + '\n\n')
    assert oracle.load_records(f) == {'c1': _rec('a', '')}


def test_dump_binds_the_project_without_a_nested_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``dump`` runs under ``asyncio.run``; the sync binder starts its own loop and
    crashed there on a real stack. The async binder must be the one used."""
    from contextlib import asynccontextmanager

    from src.db import session as db
    from src.db.repos import vlm_work
    from src.services.projects import script_binding

    bound: list[str] = []

    async def _abind(slug: str, *, opensearch_url: str | None = None) -> None:
        bound.append(slug)

    def _sync_bind(*_a: object, **_kw: object) -> None:
        raise AssertionError('sync bind_script_project must not be used inside a loop')

    @asynccontextmanager
    async def _session() -> AsyncIterator[object]:
        yield object()

    @asynccontextmanager
    async def _tx(_session: object, _project: object) -> AsyncIterator[None]:
        yield

    async def _rows(_s: object, _p: object, *, after: int, limit: int) -> list[vlm_work.OracleRow]:
        return []

    monkeypatch.setattr(script_binding, 'abind_script_project', _abind)
    monkeypatch.setattr(script_binding, 'bind_script_project', _sync_bind)
    monkeypatch.setattr(db, 'async_session_factory', lambda: _session)
    monkeypatch.setattr(db, 'project_tx', _tx)
    monkeypatch.setattr(vlm_work, 'oracle_rows', _rows)
    monkeypatch.setattr('src.config.project_context.current_project_id', lambda: 'p-id')
    args = oracle.build_parser().parse_args(
        ['dump', '--project', 'p', '--out', str(tmp_path / 'o')]
    )
    assert asyncio.run(oracle._dump(args)) == 1  # no records written
    assert bound == ['p']


def test_dump_writes_the_oracle_name_and_the_matched_answer_page_by_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import asynccontextmanager

    from src.db import session as db
    from src.db.repos import vlm_work
    from src.services.projects import script_binding

    pages = [
        [vlm_work.OracleRow(1, 'c1', 'car', 'car'), vlm_work.OracleRow(2, 'c2', 'bus', '')],
        [vlm_work.OracleRow(5, 'c3', 'van', 'bus')],
        [],
    ]
    after: list[int] = []

    async def _abind(slug: str) -> None:
        return None

    @asynccontextmanager
    async def _session() -> AsyncIterator[object]:
        yield object()

    @asynccontextmanager
    async def _tx(_session: object, _project: object) -> AsyncIterator[None]:
        yield

    async def _rows(_s: object, _p: object, *, after: int, limit: int) -> list[vlm_work.OracleRow]:
        seen.append(after)
        return pages.pop(0)

    seen = after
    monkeypatch.setattr(script_binding, 'abind_script_project', _abind)
    monkeypatch.setattr(db, 'async_session_factory', lambda: _session)
    monkeypatch.setattr(db, 'project_tx', _tx)
    monkeypatch.setattr(vlm_work, 'oracle_rows', _rows)
    monkeypatch.setattr('src.config.project_context.current_project_id', lambda: 'p-id')
    out = tmp_path / 'o.jsonl'
    args = oracle.build_parser().parse_args(['dump', '--project', 'p', '--out', str(out)])
    assert asyncio.run(oracle._dump(args)) == 0
    assert seen == [0, 2, 5]
    assert oracle.load_records(out) == {
        'c1': _rec('car', 'car'),
        'c2': _rec('bus', ''),
        'c3': _rec('van', 'bus'),
    }
