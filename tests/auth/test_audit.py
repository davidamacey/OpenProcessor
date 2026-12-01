"""The audit writer: closed kinds and outcomes, a detail with no secret in it, bounded text."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.domain.access import AUDIT_KINDS, AUDIT_OUTCOMES
from src.services.accounts import audit
from src.services.accounts.audit import AuditContext, AuditDetailError, clean_detail


SESSION: Any = object()
EVENT_ID = uuid.UUID('0192f3ab-4f10-7e83-9c26-1a7d5b0e8f49')


@pytest.fixture
def inserted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    async def insert_event(_session: Any, **fields: Any) -> uuid.UUID:
        rows.append(fields)
        return EVENT_ID

    monkeypatch.setattr(audit.audit_events, 'insert_event', insert_event)
    return rows


@pytest.mark.parametrize(
    'key',
    [
        'token',
        'password',
        'pin',
        'email',
        'name',
        'display_name',
        'secret',
        'new_email',
        'api_key_secret',
    ],
)
def test_a_detail_that_names_a_secret_is_refused(key: str) -> None:
    with pytest.raises(AuditDetailError):
        clean_detail({key: 'x'})


def test_a_detail_of_codes_counts_and_public_ids_is_kept() -> None:
    detail = {'reason': 'wrong_password', 'count': 3, 'session_id': str(EVENT_ID), 'reset': True}
    assert clean_detail(detail) == detail


def test_a_detail_over_the_limit_is_refused() -> None:
    with pytest.raises(AuditDetailError):
        clean_detail({'codes': ['x' * 100] * 30})


def test_a_nested_object_is_refused() -> None:
    with pytest.raises(AuditDetailError):
        clean_detail({'what': {'a': 1}})


@pytest.mark.asyncio
async def test_an_unknown_kind_or_outcome_raises(inserted: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match='audit kind'):
        await audit.record_in(SESSION, 'sign_up', 'ok', AuditContext())
    with pytest.raises(ValueError, match='audit outcome'):
        await audit.record_in(SESSION, 'sign_in', 'maybe', AuditContext())
    assert inserted == []


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', AUDIT_KINDS)
async def test_every_kind_is_accepted(kind: str, inserted: list[dict[str, Any]]) -> None:
    assert AUDIT_OUTCOMES
    assert await audit.record_in(SESSION, kind, 'ok', AuditContext()) == EVENT_ID
    assert inserted[-1]['kind'] == kind


@pytest.mark.asyncio
async def test_the_row_carries_the_context(inserted: list[dict[str, Any]]) -> None:
    session_id = uuid.uuid4()
    context = AuditContext(
        ip='203.0.113.9',
        user_agent='x' * 600,
        actor_user_key=7,
        session_id=session_id,
    )
    await audit.record_in(
        SESSION, 'sign_in_failed', 'refused', context, subject_user_key=9, detail={'reason': 'x'}
    )
    row = inserted[0]
    assert row['ip'] == '203.0.113.9'
    assert len(row['user_agent'].encode()) == 512
    assert (row['actor_user_key'], row['subject_user_key'], row['session_id']) == (7, 9, session_id)
    assert row['detail'] == {'reason': 'x'}


@pytest.mark.asyncio
async def test_a_bad_address_is_not_stored(inserted: list[dict[str, Any]]) -> None:
    await audit.record_in(SESSION, 'sign_out', 'ok', AuditContext(ip='not-an-ip'))
    assert inserted[0]['ip'] is None


@pytest.mark.asyncio
async def test_a_multibyte_user_agent_is_cut_on_a_character(inserted: list[dict[str, Any]]) -> None:
    await audit.record_in(SESSION, 'sign_out', 'ok', AuditContext(user_agent='é' * 400))
    cut = inserted[0]['user_agent']
    assert len(cut.encode()) <= 512
    assert set(cut) == {'é'}


@pytest.mark.asyncio
async def test_record_opens_its_own_transaction(
    monkeypatch: pytest.MonkeyPatch, inserted: list[dict[str, Any]]
) -> None:
    from contextlib import asynccontextmanager

    reasons: list[str] = []

    @asynccontextmanager
    async def fake_tx(reason: str) -> Any:
        reasons.append(reason)
        yield object()

    monkeypatch.setattr(audit, 'credential_tx', fake_tx)
    await audit.record('rate_limited', 'refused', AuditContext(ip='198.51.100.2'))
    assert reasons == ['audit rate_limited']
    assert inserted[0]['kind'] == 'rate_limited'


def test_the_audit_filter_by_person_is_described_as_the_rows_about_them() -> None:
    """The statement keeps the rows whose subject is the person (A12), not the rows they caused."""
    from src.app.factory import create_app

    parameters = create_app().openapi()['paths']['/curation/admin/audit']['get']['parameters']
    described = next(p for p in parameters if p['name'] == 'user_id')['description']
    assert described == 'Rows about this person.'
