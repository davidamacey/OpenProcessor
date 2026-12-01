"""The admin acts on a person: create, role, quota, state (``src.services.accounts.admin``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from _admin_fakes import NOW, AdminWorld, install_admin
from _world import World

from src.services.accounts import AccountRefusalError, admin, audit


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

SESSION = cast('AsyncSession', None)  # the fake repositories ignore the session
CONTEXT = audit.AuditContext(actor_user_key=1)


@pytest.fixture
def extra(monkeypatch: pytest.MonkeyPatch) -> AdminWorld:
    return install_admin(World(), monkeypatch)


def _detail(extra: AdminWorld) -> dict[str, object]:
    return extra.base.audit[-1]['detail']


@pytest.mark.asyncio
async def test_create_person_makes_a_pending_member_and_writes_user_created(
    extra: AdminWorld,
) -> None:
    created = await admin.create_person(
        SESSION,
        email='Ben@Example.test',
        display_name='Ben',
        created_by_user_key=1,
        quota_bytes=5,
        context=CONTEXT,
        now=NOW,
    )
    assert (created.role, created.state, created.email) == ('user', 'pending', 'Ben@Example.test')
    assert extra.quotas[created.user_key] == 5
    assert extra.created_by[created.user_key] == 1
    assert extra.base.kinds() == ['user_created']
    assert extra.base.audit[-1]['subject_user_key'] == created.user_key
    assert _detail(extra) == {'role': 'user', 'state': 'pending'}


@pytest.mark.asyncio
async def test_create_person_refuses_an_email_that_is_taken_whatever_its_case(
    extra: AdminWorld,
) -> None:
    extra.base.add_user(email='ben@example.test')
    with pytest.raises(AccountRefusalError) as refused:
        await admin.create_person(
            SESSION, email='BEN@example.test', display_name='Other', context=CONTEXT, now=NOW
        )
    assert (refused.value.status, refused.value.code) == (409, 'email_taken')
    assert extra.base.kinds() == []


@pytest.mark.asyncio
async def test_create_person_links_a_provider_subject_in_one_insert(extra: AdminWorld) -> None:
    created = await admin.create_person(
        SESSION,
        email='dex@example.test',
        display_name='Dex',
        state='active',
        oidc_issuer='https://idp.example.test',
        oidc_subject='abc',
        context=audit.AuditContext(),
        now=NOW,
    )
    assert created.state == 'active'
    assert extra.oidc[created.user_key] == ('https://idp.example.test', 'abc')


@pytest.mark.asyncio
async def test_create_person_refuses_values_outside_the_closed_lists(extra: AdminWorld) -> None:
    for bad in ({'role': 'root'}, {'state': 'deleted'}, {'quota_bytes': -1}):
        with pytest.raises(ValueError, match='not '):
            await admin.create_person(
                SESSION, email='x@example.test', display_name='X', context=CONTEXT, now=NOW, **bad
            )
    assert extra.base.users == {}


@pytest.mark.asyncio
async def test_set_role_changes_it_and_names_the_field_in_user_changed(extra: AdminWorld) -> None:
    person = extra.base.add_user()
    changed = await admin.set_role(SESSION, person.user_key, 'admin', context=CONTEXT, now=NOW)
    assert changed.role == 'admin'
    assert extra.base.kinds() == ['user_changed']
    assert _detail(extra) == {'field': 'role', 'from': 'user', 'to': 'admin'}


@pytest.mark.asyncio
async def test_set_role_to_the_same_role_writes_nothing(extra: AdminWorld) -> None:
    person = extra.base.add_user()
    await admin.set_role(SESSION, person.user_key, 'user', context=CONTEXT, now=NOW)
    assert extra.base.audit == []


@pytest.mark.asyncio
async def test_the_owners_role_is_protected(extra: AdminWorld) -> None:
    owner = extra.base.add_user(is_owner=True, role='admin')
    with pytest.raises(AccountRefusalError) as refused:
        await admin.set_role(SESSION, owner.user_key, 'user', context=CONTEXT, now=NOW)
    assert (refused.value.status, refused.value.code) == (409, 'owner_protected')
    assert extra.base.users[owner.user_key].role == 'admin'
    assert extra.base.audit == []


@pytest.mark.asyncio
async def test_set_quota_sets_and_clears_it_and_the_owner_may_have_one(extra: AdminWorld) -> None:
    owner = extra.base.add_user(is_owner=True, role='admin')
    await admin.set_quota(SESSION, owner.user_key, 1000, context=CONTEXT, now=NOW)
    assert extra.quotas[owner.user_key] == 1000
    assert _detail(extra) == {'field': 'quota_bytes', 'to': 1000}
    await admin.set_quota(SESSION, owner.user_key, None, context=CONTEXT, now=NOW)
    assert extra.quotas[owner.user_key] is None
    assert _detail(extra) == {'field': 'quota_bytes', 'to': None}
    with pytest.raises(ValueError, match='not '):
        await admin.set_quota(SESSION, owner.user_key, -5, context=CONTEXT, now=NOW)


@pytest.mark.asyncio
async def test_disabling_ends_sessions_and_keys_and_writes_user_disabled(
    extra: AdminWorld,
) -> None:
    person = extra.base.add_user()
    live = extra.base.sessions[1] = {
        'session_key': 1,
        'user_key': person.user_key,
        'revoked_at': None,
    }
    changed = await admin.set_state(SESSION, person.user_key, 'disabled', context=CONTEXT, now=NOW)
    assert changed.state == 'disabled'
    assert live['revoked_at'] == NOW
    assert live['revoked_reason'] == 'user_disabled'
    assert extra.keys_revoked == [person.user_key]
    assert extra.disabled_at[person.user_key] == NOW
    assert extra.base.kinds() == ['user_disabled']
    assert _detail(extra) == {'sessions_revoked': 1, 'keys_revoked': 2}


@pytest.mark.asyncio
async def test_enabling_restores_active_or_pending_by_whether_they_ever_set_up(
    extra: AdminWorld,
) -> None:
    set_up = extra.base.add_user(state='disabled')
    never = extra.base.add_user(state='disabled', password_hash=None)
    for person in (set_up, never):
        await admin.set_state(SESSION, person.user_key, 'active', context=CONTEXT, now=NOW)
    assert extra.base.users[set_up.user_key].state == 'active'
    assert extra.base.users[never.user_key].state == 'pending'
    assert extra.disabled_at[set_up.user_key] is None
    assert extra.base.kinds() == ['user_enabled', 'user_enabled']


@pytest.mark.asyncio
async def test_the_owners_state_is_protected(extra: AdminWorld) -> None:
    owner = extra.base.add_user(is_owner=True, role='admin')
    with pytest.raises(AccountRefusalError) as refused:
        await admin.set_state(SESSION, owner.user_key, 'disabled', context=CONTEXT, now=NOW)
    assert refused.value.code == 'owner_protected'
    assert extra.base.users[owner.user_key].state == 'active'
    assert extra.keys_revoked == []


@pytest.mark.asyncio
async def test_a_person_being_deleted_cannot_be_changed_and_only_active_or_disabled_can_be_set(
    extra: AdminWorld,
) -> None:
    going = extra.base.add_user(state='deleting')
    gone = extra.base.add_user(state='deleted', email=None, password_hash=None)
    for person in (going, gone):
        with pytest.raises(AccountRefusalError) as refused:
            await admin.set_state(SESSION, person.user_key, 'active', context=CONTEXT, now=NOW)
        assert refused.value.code == 'user_not_active'
        with pytest.raises(AccountRefusalError):
            await admin.set_role(SESSION, person.user_key, 'admin', context=CONTEXT, now=NOW)
    active = extra.base.add_user()
    with pytest.raises(ValueError, match='not '):
        await admin.set_state(SESSION, active.user_key, 'deleting', context=CONTEXT, now=NOW)


@pytest.mark.asyncio
async def test_an_unknown_person_is_not_found(extra: AdminWorld) -> None:
    with pytest.raises(admin.PersonNotFoundError):
        await admin.set_role(SESSION, 99, 'admin', context=CONTEXT, now=NOW)


@pytest.mark.asyncio
async def test_a_person_who_has_not_set_up_cannot_be_made_active_by_hand(extra: AdminWorld) -> None:
    waiting = extra.base.add_user(state='pending', password_hash=None)
    with pytest.raises(AccountRefusalError) as refused:
        await admin.set_state(SESSION, waiting.user_key, 'active', context=CONTEXT, now=NOW)
    assert refused.value.code == 'user_not_active'
    assert extra.base.audit == []
