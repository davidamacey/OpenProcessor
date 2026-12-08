"""The country-agreement bench of the place lookup: its interval, its bar and its label readers, and
the lookup itself against a real PostgreSQL (the db test is pending the wave run)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from scripts.bench import library_eval_places as bench


if TYPE_CHECKING:
    from pathlib import Path


def test_the_wilson_bound_is_below_the_rate_and_tightens_with_more_photos() -> None:
    small, large = bench.wilson_lower(98, 100), bench.wilson_lower(980, 1000)
    assert small < large < 0.98
    assert bench.wilson_lower(0, 0) == 0.0
    assert bench.wilson_lower(1000, 1000) > 0.99


def test_the_bar_needs_the_rate_the_bound_and_enough_photos() -> None:
    labels = [(0.0, 0.0, 'PT')] * 1_000
    assert bench.report(labels, ['PT'] * 1_000)['meets_bar'] is True
    assert bench.report(labels, ['PT'] * 970 + ['FR'] * 30)['meets_bar'] is False
    assert bench.report(labels[:999], ['PT'] * 999)['meets_bar'] is False
    missed = bench.report(labels, ['PT'] * 990 + [None] * 10)
    assert (missed['no_place'], missed['worst_confusions']) == (10, [('PT->none', 10)])


def test_labels_come_from_a_csv_or_from_the_commons_pin(tmp_path: Path) -> None:
    csv_file = tmp_path / 'l.csv'
    csv_file.write_text('lat,lon,country\n38.7,-9.1,pt\n', encoding='utf-8')
    assert bench.read_labels(csv_file) == [(38.7, -9.1, 'PT')]
    pin = tmp_path / 'pin.json'
    pin.write_text(json.dumps({'images': [{'site': 'Lisbon', 'lat': 1.0, 'lon': 2.0}]}), 'utf-8')
    assert bench.read_commons(pin, {'Lisbon': 'PT'}) == [(1.0, 2.0, 'PT')]
    with pytest.raises(SystemExit, match='Lisbon'):
        bench.read_commons(pin, {})


def test_the_lookup_connects_as_the_app_role_never_the_superuser(monkeypatch) -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    from src.db import engine

    asked: list[tuple[str, ...]] = []
    conn = SimpleNamespace(autocommit=False)

    @contextmanager
    def fake(role='app', application_name=None, **_):
        asked.append((role,))
        yield SimpleNamespace(connection=SimpleNamespace(driver_connection=conn))

    monkeypatch.setattr(engine, 'one_off_connection', fake)
    monkeypatch.setattr(bench, 'lookup', lambda c, labels: ['PT'] * len(labels))
    assert bench.lookup_as_app([(1.0, 2.0, 'PT')]) == ['PT']
    assert asked == [('app',)]
    assert conn.autocommit is True
