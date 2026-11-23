"""What one asking project's sweep records about every other project of the world.

The asker calls routes; this object holds the other projects' public ids (to scan each response
for them) and takes a snapshot of their rows before and after a write (to prove it changed none).
It also counts what it compared, so a sweep that checked nothing can be failed on the counts
(:meth:`assert_checked`).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import psycopg

from curation.cross_project_leak._row_witness import (
    ScopedTable,
    changed_tables,
    foreign_ids,
    foreign_rows_seen,
    ids_in,
    scoped_tables,
    snapshot,
    visible_ids,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

Snapshots = dict[uuid.UUID, dict[str, tuple[int, str]]]
_TEXT_TYPES = ('application/json', 'text/')


def projects_of(conninfo: str) -> dict[uuid.UUID, str]:
    """Every project of the world, id to slug (``conninfo``: the superuser's)."""
    with psycopg.connect(conninfo, autocommit=True) as conn:
        return dict(conn.execute('SELECT id, slug FROM projects').fetchall())


@dataclass
class ForeignWitness:
    """``asker``'s view of the other projects: their ids to scan for and their rows to hold still."""

    app: str
    tables: tuple[ScopedTable, ...]
    asker: uuid.UUID
    others: dict[uuid.UUID, str]
    ids: frozenset[str]
    responses_scanned: int = 0
    write_routes_compared: int = 0
    table_comparisons: int = 0
    nonempty_comparisons: int = 0

    @classmethod
    def open(cls, super_conninfo: str, app_conninfo: str, asker_slug: str) -> ForeignWitness:
        projects = projects_of(super_conninfo)
        asker = next(pid for pid, slug in projects.items() if slug == asker_slug)
        others = {pid: slug for pid, slug in projects.items() if pid != asker}
        tables = scoped_tables(super_conninfo)
        return cls(
            app_conninfo, tables, asker, others, foreign_ids(app_conninfo, tables, asker, others)
        )

    def rows_of_others(self) -> Snapshots:
        return {pid: snapshot(self.app, self.tables, pid) for pid in self.others}

    def rows_of_asker(self) -> dict[str, tuple[int, str]]:
        return snapshot(self.app, self.tables, self.asker)

    def unchanged(self, before: Snapshots, tag: str) -> list[str]:
        """Leaks: a table of another project whose rows differ from ``before``."""
        after = self.rows_of_others()
        self.write_routes_compared += 1
        out: list[str] = []
        for pid, slug in self.others.items():
            self.table_comparisons += len(before[pid])
            self.nonempty_comparisons += sum(1 for count, _d in before[pid].values() if count)
            out.extend(
                f'{tag}: the rows of {slug} changed in {table}: '
                f'{before[pid][table]} -> {after[pid][table]}'
                for table in changed_tables(before[pid], after[pid])
            )
        return out

    def scan(self, response: Any, tag: str) -> list[str]:
        """Leaks: a public id of another project in a text response."""
        if not response.headers.get('content-type', '').startswith(_TEXT_TYPES):
            return []
        self.responses_scanned += 1
        found = ids_in(response.text) & self.ids
        if found:
            # an id the asker's own rows now hold (the same photo ingested by two projects has one
            # content id) is the asker's, not another project's
            found -= visible_ids(self.app, self.tables, self.asker, owned=False)
        return [f'{tag}: response carries an id of another project: {i}' for i in sorted(found)]

    def assert_checked(self, *, routes: int, write_routes: int) -> None:
        """A sweep that checked nothing is red: every route must have been scanned and every
        write route compared, over other projects that hold rows."""
        assert len(self.ids) > 50, f'only {len(self.ids)} ids of other projects to scan for'
        assert self.responses_scanned > 0, 'no response was scanned for ids of other projects'
        assert self.responses_scanned >= routes // 2, (
            f'scanned {self.responses_scanned} responses for {routes} routes'
        )
        assert self.write_routes_compared == write_routes > 0, (
            f'compared the rows of other projects after {self.write_routes_compared} of '
            f'{write_routes} write routes'
        )
        assert self.table_comparisons > 0, 'no table of another project was compared'
        assert self.nonempty_comparisons >= write_routes * len(self.others), (
            f'only {self.nonempty_comparisons} comparisons held rows: the snapshots are vacuous'
        )


def other_rows_hidden(
    super_conninfo: str,
    app_conninfo: str,
    tables: tuple[ScopedTable, ...],
    projects: Mapping[uuid.UUID, str],
) -> tuple[list[str], int, int]:
    """Row-level security, one direct check per table and ordered pair of projects: under the
    asker's scope the table shows none of the other project's rows. Returns the leaks, the number
    of (table, pair) checks and how many of them had rows of the other project to hide."""
    leaks: list[str] = []
    checks = armed = 0
    for asker, asker_slug in projects.items():
        for other, other_slug in projects.items():
            if asker == other:
                continue
            for label, (held, seen) in foreign_rows_seen(
                app_conninfo, super_conninfo, tables, asker, other
            ).items():
                checks += 1
                armed += 1 if held else 0
                if seen:
                    leaks.append(
                        f'{label}: under {asker_slug} the app role reads {seen} of '
                        f"{other_slug}'s {held} rows"
                    )
    return leaks, checks, armed
