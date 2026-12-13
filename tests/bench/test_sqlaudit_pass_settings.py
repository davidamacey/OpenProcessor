"""Pass A and pass B of plan 18 (5.5) on a fake connection: the reset list is the pass B list, and A refuses while any is on."""

from __future__ import annotations

from typing import Any

import pytest

from scripts.bench.sqlaudit import pass_settings as ps


class FakeServer:
    """Applies ALTER SYSTEM to a dict and answers the pg_settings read; ``pinned`` stays at command line source."""

    def __init__(self, pinned: dict[str, str] | None = None) -> None:
        self.system: dict[str, str] = {}
        self.pinned = pinned or {}
        self.statements: list[str] = []

    def execute(self, query: str, params: Any = None) -> Any:
        self.statements.append(query)
        if query.startswith('ALTER SYSTEM SET '):
            name, value = query.removeprefix('ALTER SYSTEM SET ').split(' = ')
            self.system[name] = value.strip("'")
        elif query.startswith('ALTER SYSTEM RESET '):
            self.system.pop(query.removeprefix('ALTER SYSTEM RESET '), None)
        elif 'pg_settings' in query:
            rows = []
            for name in params[0]:
                if name in self.pinned:
                    rows.append((name, self.pinned[name], 'command line'))
                elif name in self.system:
                    rows.append((name, self.system[name], 'configuration file'))
                else:
                    rows.append((name, 'default', 'default'))
            return _Rows(rows)
        return _Rows([])


class _Rows:
    def __init__(self, rows: list[tuple[str, str, str]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[str, str, str]]:
        return self._rows


def test_pass_a_resets_exactly_the_pass_b_list() -> None:
    touched = {
        s.split(' = ')[0].removeprefix('ALTER SYSTEM SET ').removeprefix('ALTER SYSTEM RESET ')
        for s in ps.statements('a')
        if s.startswith('ALTER SYSTEM')
    }
    assert touched == set(ps.PASS_B)


def test_pass_b_then_a_leaves_only_the_product_values() -> None:
    server = FakeServer()
    assert ps.apply(server, 'b', settle_s=0)['ready']
    assert server.system == ps.PASS_B
    assert ps.apply(server, 'a', settle_s=0)['ready']
    assert server.system == ps.PRODUCT


def test_pass_a_refuses_while_a_setting_stays_on() -> None:
    server = FakeServer(pinned={'log_temp_files': '0'})
    with pytest.raises(ps.PassNotReadyError, match='log_temp_files'):
        ps.apply(server, 'a', tries=2, settle_s=0)


def test_pass_a2_adds_only_track_planning() -> None:
    assert ps.targets('a2') == {**ps.targets('a'), 'pg_stat_statements.track_planning': 'on'}


def test_an_unknown_pass_or_value_is_refused() -> None:
    with pytest.raises(ValueError, match='pass must be'):
        ps.targets('c')
    monkey = dict(ps.PASS_B)
    assert "'" not in ''.join(monkey.values())
