"""What one asking project's sweep records about every other project of the world.

The asker calls routes; this object holds the other projects' public ids (to scan each response
for them) and a digest of every project's rows in every scoped table (to prove a write route
changed none of another project's). A digest of every table after every route is too much to read
(``_touch_audit``): a trigger on each table says which tables a route wrote to, and only those are
digested again, against the digest the witness holds. It also counts what it compared, so a sweep
that checked nothing can be failed on the counts (:meth:`assert_checked`).
"""

from __future__ import annotations

import uuid
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import psycopg

from curation.cross_project_leak import _touch_audit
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
MIN_ARMED_PER_PROJECT = 20
"""Tables a project of the world holds rows in, at the least: fewer and the sweep proves little."""


def projects_of(conninfo: str) -> dict[uuid.UUID, str]:
    """Every project of the world, id to slug (``conninfo``: the superuser's)."""
    with psycopg.connect(conninfo, autocommit=True) as conn:
        return dict(conn.execute('SELECT id, slug FROM projects').fetchall())


@dataclass
class ForeignWitness:
    """``asker``'s view of the other projects: their ids to scan for and their rows to hold still."""

    app: psycopg.Connection
    super: psycopg.Connection
    """The two connections it reads through, kept for its life: a sweep reads around each of 700 routes."""
    tables: tuple[ScopedTable, ...]
    asker: uuid.UUID
    others: dict[uuid.UUID, str]
    ids: frozenset[str]
    digests: Snapshots
    """Every project's ``(count, md5)`` per scoped table as of the last :meth:`settle` or :meth:`after_write`."""
    armed: int = 0
    """The ``(other project, table)`` pairs that held rows when the witness opened."""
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
        _touch_audit.install(super_conninfo, tables)
        app = psycopg.connect(app_conninfo)
        sup = psycopg.connect(super_conninfo, autocommit=True)
        digests = {pid: snapshot(app, tables, pid) for pid in projects}
        witness = cls(
            app,
            sup,
            tables,
            asker,
            others,
            foreign_ids(app, tables, asker, others),
            digests,
            armed=sum(1 for pid in others for count, _d in digests[pid].values() if count),
        )
        for conn in (app, sup):
            weakref.finalize(witness, conn.close)
        return witness

    def _refresh(self) -> tuple[list[ScopedTable], Snapshots, Snapshots]:
        """Digest again the tables written to since the last call: ``(those tables, the digests held
        for them before, the digests now)``, per project; the held digests become the new ones."""
        written = _touch_audit.drain(self.super)
        touched = [t for t in self.tables if t.label in written]
        before: Snapshots = {}
        after: Snapshots = {}
        for pid, held in self.digests.items():
            before[pid] = {t.label: held[t.label] for t in touched}
            after[pid] = snapshot(self.app, touched, pid) if touched else {}
            held.update(after[pid])
        return touched, before, after

    def settle(self) -> None:
        """Take in what was written since the last call (a route's set-up, a seeded row), so the
        next :meth:`after_write` compares against the state the route started from."""
        self._refresh()

    def after_write(self, tag: str) -> tuple[list[str], bool]:
        """After a write route: ``(leaks, the asker's rows changed)``. A leak is a table of another
        project whose rows differ from what they were when the route started."""
        _touched, before, after = self._refresh()
        self.write_routes_compared += 1
        leaks: list[str] = []
        for pid, slug in self.others.items():
            self.table_comparisons += len(before[pid])
            self.nonempty_comparisons += sum(1 for count, _d in before[pid].values() if count)
            leaks.extend(
                f'{tag}: the rows of {slug} changed in {table}: '
                f'{before[pid][table]} -> {after[pid][table]}'
                for table in changed_tables(before[pid], after[pid])
            )
        return leaks, bool(changed_tables(before[self.asker], after[self.asker]))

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
        assert self.armed >= MIN_ARMED_PER_PROJECT * len(self.others), (
            f'only {self.armed} tables of the other projects held rows: a leak would change nothing'
        )
        assert self.nonempty_comparisons >= write_routes, (
            f'only {self.nonempty_comparisons} comparisons held rows: the digests are vacuous'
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
