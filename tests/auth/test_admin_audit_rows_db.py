"""Every admin act on a person leaves its audit row in the act's own transaction (chapter 13 section 5).

The services run on a real database as the application role: the act and its row commit together, and
a refused act leaves neither (pending the wave run: needs PostgreSQL 18).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from sqlalchemy import text

from src.services.accounts import AccountRefusalError, admin, audit, deletion
from src.services.accounts.credentials import credential_tx


if TYPE_CHECKING:
    from collections.abc import Sequence

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _make(pg: Any, *, role: str = 'user') -> tuple[int, uuid.UUID]:
    import psycopg
    from _accounts_rows import person

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = person(conn, role=role)
        found = conn.execute('SELECT id FROM users WHERE user_key = %s', (key,)).fetchone()
    assert found is not None
    return key, found[0]


async def _kinds(marker: str, subject: int) -> Sequence[str]:
    async with credential_tx('read audit') as session:
        rows = await session.execute(
            text(
                'SELECT kind FROM audit_events WHERE user_agent = :ua AND subject_user_key = :s '
                'ORDER BY event_key'
            ),
            {'ua': marker, 's': subject},
        )
        return list(rows.scalars().all())


@pytest.mark.asyncio
async def test_each_admin_act_on_a_person_writes_exactly_one_audit_row(pg: Any) -> None:
    admin_key, _ = _make(pg, role='admin')
    victim, victim_id = _make(pg)
    marker = f'adm-{uuid.uuid4().hex}'
    context = audit.AuditContext(actor_user_key=admin_key, user_agent=marker)

    await admin.patch_person(victim_id, {'display_name': 'Renamed'}, context=context)
    assert await _kinds(marker, victim) == ['user_changed']
    await admin.patch_person(victim_id, {'state': 'disabled'}, context=context)
    await admin.patch_person(victim_id, {'state': 'active'}, context=context)
    await admin.issue_link(victim_id, context=context)
    await deletion.schedule(victim_id, context=context)
    await deletion.cancel(victim_id, context=context)

    assert await _kinds(marker, victim) == [
        'user_changed',
        'user_disabled',
        'user_enabled',
        'setup_link_issued',
        'user_delete_scheduled',
        'user_delete_cancelled',
    ]


@pytest.mark.asyncio
async def test_a_refused_admin_change_leaves_no_audit_row_of_the_changes_before_it(pg: Any) -> None:
    admin_key, _ = _make(pg, role='admin')
    victim, victim_id = _make(pg)
    marker = f'adm-{uuid.uuid4().hex}'
    context = audit.AuditContext(actor_user_key=admin_key, user_agent=marker)

    with pytest.raises(AccountRefusalError):
        # the name change is applied first, then ``require_passkey`` is refused (no passkey): one transaction
        await admin.patch_person(
            victim_id, {'display_name': 'Half', 'require_passkey': True}, context=context
        )

    assert await _kinds(marker, victim) == []
