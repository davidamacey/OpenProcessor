"""Switch the measurement passes of plan 18 (section 5.5) at run time with ``ALTER SYSTEM``.

* ``--pass a``: timing. Product settings only: everything pass B set is reset, and ``auto_explain.log_min_duration``
  is the product's 500 ms. It refuses to report ready (exit 1) while any pass B setting is still in force.
* ``--pass a2``: pass A plus ``pg_stat_statements.track_planning=on`` (that setting's own cost, for the generic-plan
  question).
* ``--pass b``: plans. The overhead settings of pass B; its timings are not used.

All of them are reloadable superuser settings (``ALTER SYSTEM`` then ``pg_reload_conf()``,
https://www.postgresql.org/docs/18/sql-altersystem.html). A value given by a server command-line option outranks
``ALTER SYSTEM`` (https://www.postgresql.org/docs/18/config-setting.html), so the overlay
``docker/test/compose.sqlaudit.yml`` leaves ``auto_explain.log_min_duration`` off its command line; a setting still
at ``command line`` source after the reload is reported as in force, never ready. Settings: ``pg_stat_statements``
(https://www.postgresql.org/docs/18/pgstatstatements.html), ``auto_explain``
(https://www.postgresql.org/docs/18/auto-explain.html).

Connect as the superuser through the libpq environment (``PGHOST``, ``PGPORT``, ``PGUSER``, ``PGPASSWORD`` or
``PGPASSFILE``; never on the command line)::

    .venv/bin/python -m scripts.bench.sqlaudit.pass_settings --pass b
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from typing import TYPE_CHECKING, Any, Final, Protocol


if TYPE_CHECKING:
    from collections.abc import Sequence

PASS_B: Final[dict[str, str]] = {
    'pg_stat_statements.track': 'all',
    'pg_stat_statements.track_planning': 'on',
    'log_temp_files': '0',
    'deadlock_timeout': '100ms',
    'auto_explain.log_analyze': 'on',
    'auto_explain.log_buffers': 'on',
    'auto_explain.log_timing': 'off',
    'auto_explain.log_nested_statements': 'on',
    'auto_explain.log_format': 'json',
    'auto_explain.log_min_duration': '20ms',
    'auto_explain.log_parameter_max_length': '-1',
}
"""What pass B turns on; pass A resets exactly these names (a test holds the two lists equal)."""

PRODUCT: Final[dict[str, str]] = {'auto_explain.log_min_duration': '500ms'}
"""The product's value of a pass B setting that is not the server default: pass A sets it, it does not reset it."""

A2_EXTRA: Final[dict[str, str]] = {'pg_stat_statements.track_planning': 'on'}

_NAME: Final = re.compile(r'[a-z_]+(\.[a-z_]+)?')
_VALUE: Final = re.compile(r'[A-Za-z0-9_.\-]+')
SETTLE_TRIES: Final = 10
SETTLE_S: Final = 0.2
_FILE_SOURCES: Final = frozenset(
    {'configuration file', 'command line', 'environment variable', 'client'}
)
_READ: Final = (
    'SELECT name, current_setting(name), source FROM pg_settings WHERE name = ANY(%s) ORDER BY name'
)


class Connection(Protocol):
    def execute(self, query: str, params: Sequence[Any] | None = None) -> Any: ...


class PassNotReadyError(RuntimeError):
    """A pass was asked for and the server did not take it."""


def targets(which: str) -> dict[str, str | None]:
    """Name -> wanted value (``None``: reset to the server default) of every pass B setting for ``which``."""
    if which == 'b':
        return dict(PASS_B)
    wanted: dict[str, str | None] = {name: PRODUCT.get(name) for name in PASS_B}
    if which == 'a2':
        wanted.update(A2_EXTRA)
    elif which != 'a':
        raise ValueError(f'pass must be a, a2 or b, not {which!r}')
    return wanted


def statements(which: str) -> list[str]:
    """The ``ALTER SYSTEM`` statements of a pass, then the reload. Names and values are constants checked here."""
    out = []
    for name, value in targets(which).items():
        if not _NAME.fullmatch(name) or (value is not None and not _VALUE.fullmatch(value)):
            raise ValueError(f'refusing setting {name}={value!r}')
        out.append(
            f'ALTER SYSTEM RESET {name}'
            if value is None
            else f"ALTER SYSTEM SET {name} = '{value}'"
        )
    return [*out, 'SELECT pg_reload_conf()']


def effective(conn: Connection) -> dict[str, dict[str, str]]:
    """``name -> {value, source}`` of every pass B setting, as the server reports it now."""
    rows = conn.execute(_READ, (list(PASS_B),)).fetchall()
    return {name: {'value': value, 'source': source} for name, value, source in rows}


def still_on(which: str, seen: dict[str, dict[str, str]]) -> list[str]:
    """The settings that do not hold what ``which`` wants. A reset one is held only at its server default."""
    bad = []
    for name, value in targets(which).items():
        row = seen.get(name)
        if row is None:
            bad.append(f'{name}: not reported by the server')
        elif value is None and row['source'] in _FILE_SOURCES:
            bad.append(f'{name}={row["value"]} (source {row["source"]}), should be the default')
        elif value is not None and row['value'] != value:
            bad.append(f'{name}={row["value"]}, should be {value}')
    return bad


def apply(
    conn: Connection, which: str, *, tries: int = SETTLE_TRIES, settle_s: float = SETTLE_S
) -> dict[str, Any]:
    """Switch to ``which``, wait (bounded) for the reload to show, and verify. Raises :class:`PassNotReadyError`."""
    for statement in statements(which):
        conn.execute(statement)
    problems: list[str] = []
    seen: dict[str, dict[str, str]] = {}
    for _ in range(max(1, tries)):
        seen = effective(conn)
        problems = still_on(which, seen)
        if not problems:
            break
        time.sleep(settle_s)
    if problems:
        raise PassNotReadyError(f'pass {which} is not ready: ' + '; '.join(problems))
    return {'pass': which, 'ready': True, 'settings': seen}


def main(argv: Sequence[str] | None = None) -> int:
    import psycopg

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--pass', dest='which', choices=('a', 'a2', 'b'), required=True)
    which = parser.parse_args(argv).which
    with psycopg.connect(autocommit=True, connect_timeout=10) as conn:
        try:
            report = apply(conn, which)
        except PassNotReadyError as exc:
            sys.stderr.write(f'{exc}\n')
            return 1
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
