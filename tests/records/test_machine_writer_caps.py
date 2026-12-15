"""The library's retention families by writer (audit B3), offline: the groups ``open_operation`` prunes."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from src.db.repos import records
from src.domain.library_operations import (
    LIBRARY_BULK_OPS_KEEP,
    MACHINE_WRITER_CAPS,
    RULE_WRITER_PREFIX,
    rule_writer,
)
from src.services.record import human
from tests._fake_args import fake_session


def _sql(group: Any) -> str:
    return str(group.compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True}))


@pytest.mark.asyncio
async def test_a_library_operation_prunes_rule_runs_and_imports_apart_from_a_persons_acts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    groups: list[tuple[int, str]] = []

    async def prune_group(_s: Any, _p: Any, *, keep: int, group: Any) -> int:
        groups.append((keep, _sql(group)))
        return 0

    async def create(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(records, '_prune_group', prune_group)
    monkeypatch.setattr(human, 'create_label_operation', create)
    await human.open_operation(
        fake_session(),
        uuid.uuid4(),
        kind='automation_run',
        created_by=rule_writer('r'),
        params={},
        op_id=uuid.uuid4(),
    )
    [person] = [sql for keep, sql in groups if 'label_operations.created_by NOT IN' in sql]
    assert (LIBRARY_BULK_OPS_KEEP, person) in groups
    for prefix, cap in MACHINE_WRITER_CAPS.items():
        like = f"label_operations.created_by LIKE '{prefix}' || '%%'"
        unlike = f"label_operations.created_by NOT LIKE '{prefix}' || '%%'"
        assert unlike in person, 'a machine writer counts against the person cap'
        assert any(keep == cap and sql.startswith(f'({like}') for keep, sql in groups)
    assert rule_writer('r').startswith(RULE_WRITER_PREFIX)
