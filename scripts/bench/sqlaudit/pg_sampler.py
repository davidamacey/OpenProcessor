"""The 1 s ``pg_stat_activity`` sampler and the deltas of the cumulative statistics views (plan 18, section 5.5).

``sample`` reads what every backend is doing now: ``state``, ``wait_event_type`` and ``application_name``, with the
longest ``idle in transaction`` age. ``run`` repeats it once a second for at most ``--seconds`` (always bounded).
``snapshot`` and ``delta`` bracket a turn: the per-relation, per-index, per-database and I/O counters of
https://www.postgresql.org/docs/18/monitoring-stats.html are cumulative, so the turn's work is ``after - before``.

Connect through the libpq environment (``PGHOST``, ``PGPORT``, ``PGUSER``, ``PGPASSWORD`` or ``PGPASSFILE``)::

    .venv/bin/python -m scripts.bench.sqlaudit.pg_sampler --seconds 420 --out sampler.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

INTERVAL_S: Final = 1.0
MAX_SECONDS: Final = 900
"""The ceiling of ``--seconds``: a turn is at most 10 minutes (plan 5.5), with room for the warm-up."""

_ACTIVITY: Final = (
    'SELECT state, wait_event_type, application_name, '
    'COALESCE(EXTRACT(EPOCH FROM now() - state_change), 0)::float8 FROM pg_stat_activity '
    "WHERE backend_type = 'client backend' AND pid <> pg_backend_pid() AND datname = current_database()"
)
# view -> the columns that identify a row; every other numeric column is a counter
VIEWS: Final[dict[str, tuple[str, ...]]] = {
    'pg_stat_user_tables': ('relname',),
    'pg_stat_user_indexes': ('relname', 'indexrelname'),
    'pg_statio_user_tables': ('relname',),
    'pg_stat_database': ('datname',),
    'pg_stat_io': ('backend_type', 'object', 'context'),
}


def sample(conn: Any) -> dict[str, Any]:
    """One look at the client backends: counts by state, wait type and application, the oldest idle transaction."""
    by_state: Counter[str] = Counter()
    by_wait: Counter[str] = Counter()
    by_app: Counter[str] = Counter()
    idle_age = 0.0
    for state, wait, app, age in conn.execute(_ACTIVITY).fetchall():
        by_state[state or 'none'] += 1
        by_app[app or 'none'] += 1
        if wait:
            by_wait[wait] += 1
        if state in ('idle in transaction', 'idle in transaction (aborted)'):
            idle_age = max(idle_age, float(age))
    return {
        'states': dict(by_state),
        'waits': dict(by_wait),
        'applications': dict(by_app),
        'idle_in_transaction_age_s': idle_age,
    }


def run(
    conn: Any,
    seconds: float,
    *,
    interval: float = INTERVAL_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Samples once an ``interval`` until ``seconds`` have passed; at least one sample, never more than the bound."""
    if not 0 < seconds <= MAX_SECONDS:
        raise ValueError(f'--seconds must be in (0, {MAX_SECONDS}], not {seconds}')
    end = clock() + seconds
    samples = []
    while True:
        started = clock()
        samples.append({'t': started, **sample(conn)})
        if started + interval >= end:
            return samples
        sleep(max(0.0, interval - (clock() - started)))


def summarise(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The peaks and means of a run: backends, waits by type, applications, the longest idle transaction."""
    if not samples:
        return {'samples': 0}
    totals = [sum(s['states'].values()) for s in samples]
    waits: Counter[str] = Counter()
    peak_app: dict[str, int] = {}
    for s in samples:
        waits.update(s['waits'])
        for app, n in s['applications'].items():
            peak_app[app] = max(peak_app.get(app, 0), n)
    return {
        'samples': len(samples),
        'backends_mean': sum(totals) / len(totals),
        'backends_max': max(totals),
        'idle_in_transaction_samples': sum(
            1 for s in samples if s['states'].get('idle in transaction')
        ),
        'idle_in_transaction_max_age_s': max(s['idle_in_transaction_age_s'] for s in samples),
        'wait_samples_by_type': dict(waits),
        'peak_backends_by_application': peak_app,
    }


def snapshot(conn: Any) -> dict[str, dict[tuple[Any, ...], dict[str, float]]]:
    """Every row of the cumulative views, as ``view -> key -> {counter: value}`` (numeric columns only)."""
    out: dict[str, dict[tuple[Any, ...], dict[str, float]]] = {}
    for view, key_columns in VIEWS.items():
        cursor = conn.execute(f'SELECT * FROM {view}')  # nosec B608  constant view names
        names = [c.name for c in cursor.description]
        rows: dict[tuple[Any, ...], dict[str, float]] = {}
        for row in cursor.fetchall():
            record = dict(zip(names, row, strict=True))
            key = tuple(record[c] for c in key_columns)
            rows[key] = {
                n: float(v)
                for n, v in record.items()
                if n not in key_columns and isinstance(v, (int, float)) and not isinstance(v, bool)
            }
        out[view] = rows
    return out


def delta(
    before: dict[str, dict[tuple[Any, ...], dict[str, float]]],
    after: dict[str, dict[tuple[Any, ...], dict[str, float]]],
) -> dict[str, list[dict[str, Any]]]:
    """What a turn did: per row, the counters that grew. A row that is new counts from zero; a row with no growth is dropped."""
    out: dict[str, list[dict[str, Any]]] = {}
    for view, rows in after.items():
        grown = []
        for key, counters in rows.items():
            old = before.get(view, {}).get(key, {})
            change = {n: v - old.get(n, 0.0) for n, v in counters.items() if v - old.get(n, 0.0)}
            if change:
                grown.append({'key': list(key), 'delta': change})
        out[view] = grown
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import psycopg

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--seconds', type=float, required=True, help=f'at most {MAX_SECONDS}')
    parser.add_argument('--out', required=True, help='JSON file for the samples and their summary')
    a = parser.parse_args(argv)
    with psycopg.connect(
        autocommit=True, connect_timeout=10, application_name='op-sqlaudit-sampler'
    ) as conn:
        samples = run(conn, a.seconds)
    with Path(a.out).open('w', encoding='utf-8') as fh:
        json.dump({'summary': summarise(samples), 'samples': samples}, fh, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
