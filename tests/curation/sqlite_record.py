"""``item_state`` rows in SQLite, so a test runs the real selection SQL with no database (lane S9e-ii).

The label-operation selections are SQL fragments over ``item_state s``; their logic (not their plan)
is checked by running them on rows. :func:`to_sqlite` maps the two PostgreSQL forms they use
(``= ANY(:list)``, bound lists) to SQLite; :class:`SqliteSession` runs the repository statements
(``text`` with named binds) on such a database and answers rows with attribute access, ``crop_id``
as a ``UUID`` as the driver returns it.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from types import SimpleNamespace
from typing import Any

from src.db.models.item_state import ItemStateRow


COLUMNS = [c.name for c in ItemStateRow.__table__.columns]
_ANY = re.compile(r'=\s*ANY\(:(\w+)\)')


def to_sqlite(sql: str, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """``sql`` with ``= ANY(:x)`` as a membership test of the JSON list bound to ``x``."""
    out = _ANY.sub(r'IN (SELECT value FROM json_each(:\1))', sql)
    return out, {k: json.dumps(v) if isinstance(v, list) else v for k, v in params.items()}


def make_db(
    rows: list[dict[str, Any]], classes: dict[int, str] | None = None
) -> sqlite3.Connection:
    """A database with ``item_state`` (every column of the model, ``None`` unless a row sets it) and
    ``project_classes`` (``class_id`` to ``name``) for the project ``'p'``."""
    db = sqlite3.connect(':memory:')
    db.execute(f'CREATE TABLE item_state ({", ".join(COLUMNS)})')
    db.execute('CREATE TABLE project_classes (project_id, class_id, name)')
    for n, row in enumerate(rows, start=1):
        full = dict.fromkeys(COLUMNS)
        full.update(
            item_key=n,
            project_id='p',
            crop_id=uuid.uuid4().hex,
            class_validated=False,
            excluded=False,
            holdout=False,
            audit_sample=False,
        )
        full.update(row)
        db.execute(
            f'INSERT INTO item_state VALUES ({", ".join("?" * len(COLUMNS))})',
            [full[c] for c in COLUMNS],
        )
    db.executemany("INSERT INTO project_classes VALUES ('p', ?, ?)", list((classes or {}).items()))
    return db


class _Row(SimpleNamespace):
    def __getitem__(self, index: int) -> Any:
        return list(vars(self).values())[index]

    def __iter__(self) -> Any:
        return iter(vars(self).values())


class _Result:
    def __init__(self, rows: list[_Row]) -> None:
        self._rows = rows

    def __iter__(self) -> Any:
        return iter(self._rows)

    def all(self) -> list[_Row]:
        return self._rows

    def one(self) -> _Row:
        assert len(self._rows) == 1
        return self._rows[0]

    def scalar_one(self) -> Any:
        return self.one()[0]


class SqliteSession:
    """Just enough of ``AsyncSession`` for the selection reads: ``execute(text(...), params)``."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db
        self.statements: list[str] = []

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> _Result:
        sql, bound = to_sqlite(str(statement), dict(params or {}))
        self.statements.append(sql)
        # a bind a statement does not name is dropped by SQLite itself
        cursor = self.db.execute(sql, {k: _scalar(v) for k, v in bound.items()})
        names = [d[0] for d in cursor.description or []]
        return _Result(
            [
                _Row(**{n: _out(n, v) for n, v in zip(names, row, strict=True)})
                for row in cursor.fetchall()
            ]
        )


def _scalar(value: Any) -> Any:
    return str(value) if isinstance(value, uuid.UUID) else value


def _out(name: str, value: Any) -> Any:
    return uuid.UUID(value) if name == 'crop_id' and isinstance(value, str) else value
