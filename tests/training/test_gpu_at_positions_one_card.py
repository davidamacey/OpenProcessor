"""``gpu_devices.at_positions`` names one row per card, the most recently seen.

Two hosts that record the same card at the same index leave two rows of one ``gpu_uuid``; a claim
built from both would list the card twice. The session is a stand-in that keeps the statement, which
is compiled for PostgreSQL; the rows on a real database are in ``test_reserve_by_uuid``.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from src.db.repos import gpu_devices
from tests._fake_args import fake_as


class _Recorder:
    def __init__(self) -> None:
        self.statement: Any = None

    def execute(self, statement: Any) -> Any:
        self.statement = statement

        class _Empty:
            def scalars(self) -> list[Any]:
                return []

        return _Empty()


def test_two_hosts_reporting_one_card_at_one_index_are_one_card() -> None:
    session = _Recorder()
    assert gpu_devices.at_positions(fake_as(Session, session), [0]) == []
    sql = str(session.statement.compile(dialect=postgresql.dialect()))
    assert 'DISTINCT ON (gpu_devices.gpu_uuid)' in sql
    assert 'ORDER BY gpu_devices.gpu_uuid, gpu_devices.seen_at DESC' in sql
