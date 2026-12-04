"""Who may call each partner route (chapter 15 INTERFACE section 12, lane L-PA): every row of this lane's
access table as every principal.

Offline: the route class and the scope a key needs, for a person's session, each kind of key and a limited key.
Database tier (``-m db``, pending the wave run): the owner routes as the owner, an admin who is not the owner,
the partner and a stranger; the partner routes as the partner, the owner, a person of another library, a
person with no share, a person of a disabled state and nobody at all (a link visitor has no person).
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from _accounts_rows import person
from _exclusion_worlds import _sql
from _people import named
from _sharing_rows import library, partner
from test_partners import _PARTNER_ROUTES, _as, _make, _own, refused_status

from src.core.auth import AccessRules, Principal, _authorize
from src.core.exceptions import RequestRejectedError
from src.routers._access import required_scope, route_class
from src.services.accounts import AccountRefusalError
from src.services.accounts.audit import AuditContext
from src.services.sharing import guard, partners


if TYPE_CHECKING:
    from fastapi import Request

_RULES = AccessRules(route_class=route_class, required_scope=required_scope)
_REQUEST = cast(
    'Request', SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(access_rules=_RULES)))
)
L = '/curation/projects/{project}/library/partners'

_ROUTES: dict[tuple[str, str], str] = {
    ('GET', '/curation/shared/partners'): 'curation.read',
    **{('GET', path): 'library.read' for path in _PARTNER_ROUTES},
    ('GET', L): 'library.read',
    ('POST', L): 'library.write',
    ('PATCH', f'{L}/{{partner_id}}'): 'library.write',
    ('DELETE', f'{L}/{{partner_id}}'): 'library.write',
}


def _key(*scopes: str, **fields: Any) -> Principal:
    return Principal(kind='user', user_key=5, scopes=frozenset(scopes), **fields)


@pytest.mark.parametrize(('method', 'path'), sorted(_ROUTES))
def test_each_route_needs_the_scope_of_its_class_and_a_session_holds_every_scope(
    method: str, path: str
) -> None:
    needed = _ROUTES[(method, path)]
    klass = route_class(method, path)
    assert klass is not None
    assert required_scope(klass, method, path) == needed
    every = ('curation.read', 'curation.write', 'library.read', 'library.write')
    _authorize(_REQUEST, _key(*every, session_key=1), klass, method, path)
    _authorize(_REQUEST, _key(needed), klass, method, path)
    others = [s for s in every if s != needed]
    with pytest.raises(AccountRefusalError) as caught:
        _authorize(_REQUEST, _key(*others), klass, method, path)
    assert (caught.value.status, caught.value.code) == (403, 'scope_missing')


@pytest.mark.parametrize(
    ('method', 'path'), sorted(p for p in _ROUTES if p[1].startswith('/curation/shared/partners/'))
)
def test_a_key_limited_to_one_library_reaches_no_partner_route(method: str, path: str) -> None:
    limited = _key('library.read', 'library.write', project_id=uuid.uuid4())
    with pytest.raises(AccountRefusalError) as caught:
        _authorize(_REQUEST, limited, 'shared', method, path)
    assert (caught.value.status, caught.value.code) == (403, 'scope_missing')


@pytest.mark.parametrize(('method', 'path'), sorted(_ROUTES))
def test_a_job_or_service_key_without_the_scope_reaches_no_partner_route(
    method: str, path: str
) -> None:
    klass = route_class(method, path)
    assert klass is not None
    for kind in ('job', 'service'):
        principal = Principal(kind=kind, scopes=frozenset({'inference'}))
        with pytest.raises(AccountRefusalError):
            _authorize(_REQUEST, principal, klass, method, path)


# --- the database tier ------------------------------------------------------------------------------------------


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_owner_routes_as_every_person(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    admin = person(super_conn, role='admin')
    stranger = person(super_conn)
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id)))
    outcomes: dict[str, int] = {}
    for label, who in (('admin', admin), ('stranger', stranger), ('partner', friend)):
        outcomes[label] = await refused_status(
            who, world, partners.list_partners(world['project'], who)
        )
        assert (
            await refused_status(
                who,
                world,
                partners.revoke_partner(
                    world['project'], who, made.partner_id, AuditContext(actor_user_key=who)
                ),
            )
            == 404
        )
    assert outcomes == {'admin': 404, 'stranger': 404, 'partner': 404}
    assert [
        p.partner_id
        for p in (
            await _as(owner_key, world, partners.list_partners(world['project'], owner_key))
        ).partners
    ] == [made.partner_id]
    with pytest.raises(RequestRejectedError):
        await _as(owner_key, world, partners.list_partners(world['project'], None))


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_partner_routes_as_every_person(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    stranger = person(super_conn)
    other = library(super_conn, 'authz-other')
    other_friend = person(super_conn)
    other_key = partner(super_conn, other, other_friend)
    other_id = super_conn.execute(
        'SELECT partner_id FROM partner_shares WHERE partner_key = %s', (other_key,)
    ).fetchone()[0]
    disabled, disabled_id = named(super_conn, 'Dis')
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id)))
    await _as(owner_key, world, _make(owner_key, world, str(disabled_id)))
    disabled_share = super_conn.execute(
        'SELECT partner_id FROM partner_shares WHERE partner_user_key = %s', (disabled,)
    ).fetchone()[0]
    super_conn.execute("UPDATE users SET state = 'disabled' WHERE user_key = %s", (disabled,))
    allowed = {'partner': friend}
    refused = {
        'owner': (made.partner_id, owner_key),
        'stranger': (made.partner_id, stranger),
        'partner of another library': (made.partner_id, other_friend),
        'person of another library on its own share': (str(other_id), friend),
        'disabled partner': (str(disabled_share), disabled),
        'nobody (a link visitor has no person)': (made.partner_id, None),
        'malformed id': ('not-an-id', friend),
    }
    for who in allowed.values():
        async with guard.partner_binding(made.partner_id, user_key=who, method='GET') as scope:
            assert scope.role == 'partner'
    for label, (share, who) in refused.items():
        with pytest.raises(RequestRejectedError) as caught:
            async with guard.partner_binding(share, user_key=who, method='GET'):
                pass
        assert (caught.value.status_code, caught.value.detail['error']) == (
            404,
            'share_not_found',
        ), label
    assert (
        _sql(
            world['pg'],
            'SELECT count(*) FROM partner_shares WHERE project_id = %s',
            world['project'],
        )[0][0]
        == 2
    )
