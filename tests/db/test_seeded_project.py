"""``seeded_project`` resolves the slug the gate passes in ``OP_CH2_SEED_PROJECT``.

The gate names the project by slug (every other plan test looks it up that way); the shared helper
used to parse the value as a UUID, so a slug raised ``ValueError`` before any plan ran.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from _item_read_support import seeded_project


pytestmark = pytest.mark.db

ID = uuid.uuid4()


class _Conn:
    def __init__(self, rows: dict[str, uuid.UUID]) -> None:
        self.rows = rows

    def execute(self, _sql: str, params: tuple[Any, ...]) -> _Conn:
        self.slug = params[0]
        return self

    def fetchone(self) -> tuple[uuid.UUID] | None:
        found = self.rows.get(self.slug)
        return None if found is None else (found,)


def test_a_slug_is_resolved_to_the_project_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_CH2_SEED_PROJECT', 'ch2-seed-1m')
    assert seeded_project(_Conn({'ch2-seed-1m': ID})) == ID


def test_no_variable_means_no_seeded_project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_CH2_SEED_PROJECT', raising=False)
    assert seeded_project(_Conn({})) is None


def test_a_slug_that_names_no_project_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_CH2_SEED_PROJECT', 'nope')
    with pytest.raises(AssertionError, match='names no project: nope'):
        seeded_project(_Conn({}))
