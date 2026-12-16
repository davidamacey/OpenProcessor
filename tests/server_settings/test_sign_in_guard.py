"""Turning password sign-in off must not lock everyone out (plan 25 card E7), and the terminal's way back.

The row is in memory and the provider's discovery fetch is replaced; the check against a real provider is the accounts
kit's ``oidc`` row (pending the wave run). The statements on PostgreSQL are ``tests/db/test_server_settings_plan.py``."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos import server_settings as repo
from src.services.accounts.oidc_provider import ProviderConfig, ProviderError
from src.services.server_settings import service, sign_in_guard
from src.services.server_settings.model import InvalidSectionError, UnreadableServerSettingsError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROVIDER = {'oidc_issuer': 'https://idp.example.test', 'oidc_client_id': 'op-client'}
OFF = {'sign_in': {'password_sign_in': False}}


class Row:
    def __init__(self) -> None:
        self.stored: repo.Stored | None = None
        self.fetched: list[ProviderConfig] = []
        self.answers = True
        self.saved: list[tuple[dict[str, Any], int]] = []


@pytest.fixture
def row(monkeypatch: pytest.MonkeyPatch) -> Row:
    state = Row()

    @asynccontextmanager
    async def tx(_reason: str) -> AsyncIterator[None]:
        yield None

    async def read(_session: Any) -> repo.Stored | None:
        return state.stored

    async def discovery(config: ProviderConfig) -> None:
        state.fetched.append(config)
        if not state.answers:
            raise ProviderError('status 503')

    async def save(changes: Any, *, expected_revision: int, context: Any) -> None:
        state.saved.append((dict(changes), expected_revision))

    monkeypatch.setattr(sign_in_guard, 'credential_tx', tx)
    monkeypatch.setattr(sign_in_guard.repo, 'read', read)
    monkeypatch.setattr(sign_in_guard, 'verify_discovery', discovery)
    monkeypatch.setattr(service, 'save', save)
    return state


@pytest.mark.asyncio
async def test_off_with_no_provider_is_refused_naming_the_field(row: Row) -> None:
    with pytest.raises(InvalidSectionError) as caught:
        await sign_in_guard.check_password_off(OFF, expected_revision=0)
    assert caught.value.errors[0]['loc'] == ('body', 'sign_in', 'password_sign_in')
    assert row.fetched == []


@pytest.mark.asyncio
async def test_off_with_half_a_provider_is_refused(row: Row) -> None:
    row.stored = repo.Stored({'sign_in': {'oidc_issuer': PROVIDER['oidc_issuer']}}, 3)
    with pytest.raises(InvalidSectionError):
        await sign_in_guard.check_password_off(OFF, expected_revision=3)


@pytest.mark.asyncio
async def test_off_with_a_provider_that_does_not_answer_is_refused_and_says_only_that(
    row: Row,
) -> None:
    row.stored = repo.Stored({'sign_in': PROVIDER}, 3)
    row.answers = False
    with pytest.raises(InvalidSectionError) as caught:
        await sign_in_guard.check_password_off(OFF, expected_revision=3)
    assert 'did not answer' in caught.value.errors[0]['msg']
    assert 'idp.example.test' not in str(caught.value.errors)


@pytest.mark.asyncio
async def test_off_with_a_provider_that_answers_is_allowed_after_one_fetch_of_its_document(
    row: Row,
) -> None:
    row.stored = repo.Stored({'sign_in': PROVIDER}, 3)
    await sign_in_guard.check_password_off(OFF, expected_revision=3)
    assert [c.issuer for c in row.fetched] == [PROVIDER['oidc_issuer']]


@pytest.mark.asyncio
async def test_the_provider_may_arrive_in_the_same_change_that_turns_the_password_off(
    row: Row,
) -> None:
    await sign_in_guard.check_password_off(
        {'sign_in': {'password_sign_in': False, **PROVIDER}}, expected_revision=0
    )
    assert len(row.fetched) == 1


@pytest.mark.asyncio
async def test_a_change_that_leaves_the_password_on_or_is_for_another_section_makes_no_fetch(
    row: Row,
) -> None:
    await sign_in_guard.check_password_off(
        {'sign_in': {'password_min_length': 12}}, expected_revision=0
    )
    await sign_in_guard.check_password_off({'exports': {'keep_last': 2}}, expected_revision=0)
    assert row.fetched == []


@pytest.mark.asyncio
async def test_a_change_to_the_provider_while_the_password_is_off_meets_the_same_check(
    row: Row,
) -> None:
    row.stored = repo.Stored({'sign_in': {**PROVIDER, 'password_sign_in': False}}, 4)
    row.answers = False
    with pytest.raises(InvalidSectionError):
        await sign_in_guard.check_password_off(
            {'sign_in': {'oidc_scopes': ['openid']}}, expected_revision=4
        )


@pytest.mark.asyncio
async def test_a_stale_revision_is_left_to_the_save_to_answer_409(row: Row) -> None:
    row.stored = repo.Stored({}, 5)
    await sign_in_guard.check_password_off(OFF, expected_revision=2)
    assert row.fetched == []


@pytest.mark.asyncio
async def test_the_terminal_turns_password_sign_in_on_with_no_fetch_and_no_provider(
    row: Row,
) -> None:
    row.stored = repo.Stored({'sign_in': {'password_sign_in': False, **PROVIDER}}, 6)
    await sign_in_guard.set_password_sign_in(on=True)
    assert row.saved == [({'sign_in': {'password_sign_in': True}}, 6)]
    assert row.fetched == []


@pytest.mark.asyncio
async def test_the_terminal_turns_it_on_on_a_database_with_no_settings_row(row: Row) -> None:
    await sign_in_guard.set_password_sign_in(on=True)
    assert row.saved == [({'sign_in': {'password_sign_in': True}}, 0)]


@pytest.mark.asyncio
async def test_the_terminal_turning_it_off_meets_the_check_of_the_screen(row: Row) -> None:
    with pytest.raises(InvalidSectionError):
        await sign_in_guard.set_password_sign_in(on=False)
    assert row.saved == []


@pytest.mark.asyncio
async def test_a_broken_sign_in_section_is_repaired_by_the_terminal_through_the_one_save() -> None:
    """The real merge: the broken section is replaced by the change, not carried over."""
    from src.services.server_settings.model import ServerSettings, merged_document

    broken = {'sign_in': {'password_min_length': 3}}
    with pytest.raises(UnreadableServerSettingsError):
        ServerSettings.from_document(broken)
    repaired = merged_document(broken, {'sign_in': {'password_sign_in': True}})
    assert ServerSettings.from_document(repaired).sign_in.password_sign_in is True
