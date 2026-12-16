"""Partner sharing (chapter 15 INTERFACE sections 4, 6 and 11, lane L-PA).

Offline: the owner's routes with the service replaced (statuses, the wire, the words), the refusals that need no
database (nobody to share with, a choice the library's location policy refuses), the routes' classes and
roles. Database tier (``-m db``, pending the wave run): a partner's page is the owner's library under
``where_media`` with every planted kind of photo left out (a video is not one of them), serves no favourite, pick
or person, month counts include videos, ending a share is the next request's 404, a disabled or deleting owner's partner gets 404, a
person who is not the library's owner cannot make a share, and the email and audit rows are written with it.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal, cast

import pytest
from _exclusion_worlds import _sql, add_june_photo, create_person_rule
from _people import named
from _share_world import MEMBERS
from fastapi import FastAPI, Request
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from src.config.project_context import bind_project
from src.core.auth import Principal, current_principal
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.db.session import actor_refusal, async_session_factory, bind_user_actor, project_tx
from src.domain.share_roles import PARTNER, ROUTE_ROLES
from src.domain.share_words import MAX_PARTNERS_PER_LIBRARY, PARTNER_REFUSAL_WORDS
from src.routers._access import route_class
from src.routers.curation.sharing import owner, recipient
from src.schemas.curation.sharing import PartnerCreate, PartnerEdit, PartnerShare, PartnerShares
from src.schemas.curation.sharing_reads import SharedPartners
from src.services.accounts.audit import AuditContext
from src.services.library.scope import require_library
from src.services.sharing import directory, guard, partners
from src.services.sharing.email import outbox
from tests._server_settings_fake import mail_enabled


PROJECT = uuid.UUID('00000000-0000-4000-8000-0000000000a1')
OWNER = Principal(
    kind='user',
    scopes=frozenset(),
    user_key=11,
    user_id=uuid.UUID('00000000-0000-4000-8000-0000000000b1'),
    session_key=1,
)
PARTNER_ID = '00000000-0000-4000-8000-0000000000c1'
USER_ID = '00000000-0000-4000-8000-0000000000d1'
UNKNOWN_ID = '00000000-0000-4000-8000-0000000000e1'
ROW = PartnerShare(
    partner_id=PARTNER_ID,
    user_id=USER_ID,
    display_name='Alex',
    details='coarse',
    allow_download=True,
    include_plate_text=False,
    created_at='2026-12-03T09:30:00Z',
)


class _Calls:
    def __init__(self) -> None:
        self.seen: list[tuple[Any, ...]] = []


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    made = _Calls()

    async def list_partners(project: uuid.UUID, user_key: int | None) -> PartnerShares:
        made.seen.append(('list', project, user_key))
        return PartnerShares(partners=[ROW])

    async def create_partner(
        project: uuid.UUID, user_key: int | None, body: PartnerCreate, context: AuditContext
    ) -> PartnerShare:
        made.seen.append(('create', project, user_key, body.details, context.actor_user_key))
        return ROW

    async def edit_partner(
        project: uuid.UUID, user_key: int | None, partner_id: str, body: PartnerEdit
    ) -> PartnerShare:
        made.seen.append(('edit', project, user_key, partner_id, body.model_fields_set))
        return ROW

    async def revoke_partner(
        project: uuid.UUID, user_key: int | None, partner_id: str, context: AuditContext
    ) -> None:
        made.seen.append(('revoke', project, user_key, partner_id, context.actor_user_key))

    for name, fake in (
        ('list_partners', list_partners),
        ('create_partner', create_partner),
        ('edit_partner', edit_partner),
        ('revoke_partner', revoke_partner),
    ):
        monkeypatch.setattr(partners, name, fake)
    monkeypatch.setattr(owner, 'current_project_id', lambda: PROJECT)
    return made


def _signed_in(request: Request) -> Principal:
    request.state.principal = OWNER
    return OWNER


@pytest.fixture
def client(calls: _Calls) -> TestClient:
    app = FastAPI()
    app.exception_handler(RequestRejectedError)(request_rejected_response)
    app.include_router(owner.router, prefix='/curation/projects/{project}')
    app.dependency_overrides[current_principal] = _signed_in
    app.dependency_overrides[require_library] = lambda: None
    return TestClient(app)


L = '/curation/projects/lib/library'


# --- the owner's routes, offline -------------------------------------------------------------------------------


def test_the_owner_lists_makes_edits_and_ends_partner_shares(
    client: TestClient, calls: _Calls
) -> None:
    listed = client.get(f'{L}/partners')
    assert listed.status_code == 200
    assert [p['partner_id'] for p in listed.json()['partners']] == [PARTNER_ID]
    made = client.post(
        f'{L}/partners', json={'user_id': USER_ID, 'details': 'coarse', 'allow_download': False}
    )
    assert made.status_code == 201
    assert made.json() == ROW.model_dump()
    edited = client.patch(f'{L}/partners/{PARTNER_ID}', json={'allow_download': False})
    assert edited.status_code == 200
    ended = client.delete(f'{L}/partners/{PARTNER_ID}')
    assert (ended.status_code, ended.content) == (204, b'')
    assert calls.seen == [
        ('list', PROJECT, 11),
        ('create', PROJECT, 11, 'coarse', 11),
        ('edit', PROJECT, 11, PARTNER_ID, {'allow_download'}),
        ('revoke', PROJECT, 11, PARTNER_ID, 11),
    ]


@pytest.mark.parametrize(
    ('method', 'path', 'body'),
    [
        ('post', f'{L}/partners', {'user_id': USER_ID, 'details': 'everything'}),
        ('post', f'{L}/partners', {'details': 'keep'}),
        ('patch', f'{L}/partners/{PARTNER_ID}', {}),
        ('patch', f'{L}/partners/{PARTNER_ID}', {'details': 'nothing'}),
    ],
)
def test_a_body_with_an_unknown_choice_or_no_change_is_refused_before_the_service(
    client: TestClient, calls: _Calls, method: str, path: str, body: dict[str, Any]
) -> None:
    assert client.request(method, path, json=body).status_code == 422
    assert calls.seen == []


# --- the refusals that need no database --------------------------------------------------------------------------


@pytest.fixture
def directory_with(monkeypatch: pytest.MonkeyPatch) -> dict[uuid.UUID, int]:
    active: dict[uuid.UUID, int] = {}

    async def active_keys(ids: Any) -> dict[uuid.UUID, int]:
        return {i: active[i] for i in ids if i in active}

    monkeypatch.setattr(directory, 'active_keys', active_keys)
    return active


def _policy(monkeypatch: pytest.MonkeyPatch, policy: str) -> None:
    async def read(*, fresh: bool = False) -> tuple[str, int]:
        assert fresh
        return policy, 1

    monkeypatch.setattr(partners, 'read_location_policy', read)


async def _create(details: str = 'keep', user_id: str | None = None) -> PartnerShare:
    return await partners.create_partner(
        PROJECT,
        11,
        PartnerCreate(user_id=user_id or USER_ID, details=details),
        AuditContext(actor_user_key=11),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('wire', ['not-an-id', UNKNOWN_ID])
async def test_a_person_who_is_not_active_or_not_there_is_share_unknown_user(
    wire: str, directory_with: dict[uuid.UUID, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _policy(monkeypatch, 'store')
    with pytest.raises(RequestRejectedError) as caught:
        await _create(user_id=wire)
    assert caught.value.status_code == 422
    assert caught.value.detail == {
        'error': 'share_unknown_user',
        'message': PARTNER_REFUSAL_WORDS['share_unknown_user'],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('policy', 'details'),
    [
        ('store_coarse', 'keep'),
        ('drop', 'keep'),
        ('drop', 'coarse'),
    ],
)
async def test_a_choice_the_library_location_policy_does_not_allow_is_refused(
    policy: str,
    details: str,
    directory_with: dict[uuid.UUID, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory_with[uuid.UUID(USER_ID)] = 12
    _policy(monkeypatch, policy)
    with pytest.raises(RequestRejectedError) as caught:
        await _create(details)
    assert caught.value.status_code == 422
    assert caught.value.detail['error'] == 'share_details_refused'


def test_every_refusal_of_the_lane_has_a_status_an_error_code_and_a_sentence() -> None:
    for code in PARTNER_REFUSAL_WORDS:
        refused = partners._refused(code)
        assert refused.detail['message']
        assert refused.detail['error'] in {
            'share_self',
            'share_unknown_user',
            'share_details_refused',
            'name_conflict',
            'validation_failed',
            'not_found',
        }
    assert str(MAX_PARTNERS_PER_LIBRARY) in partners._refused('too_many_partners').detail['message']


def test_the_picture_prefix_of_a_partner_share_is_its_own_and_never_the_owners() -> None:
    base = partners.partner_base('/curation', PARTNER_ID.upper())
    assert base == f'/curation/shared/partners/{PARTNER_ID}'
    assert '/projects/' not in base
    with pytest.raises(ValueError, match='badly formed'):
        partners.partner_base('/curation', 'not-an-id')


# --- classes and roles ------------------------------------------------------------------------------------------


_PARTNER_ROUTES = (
    '/curation/shared/partners/{partner_id}',
    '/curation/shared/partners/{partner_id}/photos',
    '/curation/shared/partners/{partner_id}/photos/{image_id}',
    '/curation/shared/partners/{partner_id}/photos/{image_id}/thumbnail',
    '/curation/shared/partners/{partner_id}/photos/{image_id}/preview',
    '/curation/shared/partners/{partner_id}/photos/{image_id}/full',
    '/curation/shared/partners/{partner_id}/photos/{image_id}/download',
    '/curation/shared/partners/{partner_id}/videos/{image_id}/playback',
    '/curation/shared/partners/{partner_id}/videos/{image_id}/file',
    '/curation/shared/partners/{partner_id}/videos/{image_id}/download',
)


@pytest.mark.parametrize('path', _PARTNER_ROUTES)
def test_a_partner_route_is_a_shared_route_for_the_partner_role_and_reads_only(path: str) -> None:
    assert route_class('GET', path) == 'shared'
    assert ROUTE_ROLES[('GET', path)] == PARTNER
    for method in ('POST', 'PUT', 'PATCH', 'DELETE'):
        assert (method, path) not in ROUTE_ROLES


def test_the_list_of_partner_libraries_is_for_a_person_and_the_owner_routes_are_member_routes() -> (
    None
):
    assert route_class('GET', '/curation/shared/partners') == 'user'
    for method, path in (
        ('GET', '/curation/projects/{project}/library/partners'),
        ('POST', '/curation/projects/{project}/library/partners'),
        ('PATCH', '/curation/projects/{project}/library/partners/{partner_id}'),
        ('DELETE', '/curation/projects/{project}/library/partners/{partner_id}'),
    ):
        assert route_class(method, path) == 'member'


def test_the_application_mounts_exactly_the_partner_routes_of_the_card() -> None:
    from src.main import app

    found = {
        (method, ctx.path)
        for ctx in iter_route_contexts(app.routes)
        for method in getattr(ctx, 'methods', None) or ()
        if ctx.path and '/partners' in ctx.path and method != 'HEAD'
    }
    expected = {
        ('GET', '/curation/shared/partners'),
        *(('GET', p) for p in _PARTNER_ROUTES),
        ('GET', '/curation/projects/{project}/library/partners'),
        ('POST', '/curation/projects/{project}/library/partners'),
        ('PATCH', '/curation/projects/{project}/library/partners/{partner_id}'),
        ('DELETE', '/curation/projects/{project}/library/partners/{partner_id}'),
    }
    assert found == expected


# --- the recipient's list, offline ---------------------------------------------------------------------------------


@pytest.fixture
def recipient_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    async def libraries(user_key: int) -> SharedPartners:
        assert user_key == 11
        return SharedPartners(partners=[], sentence='none yet')

    monkeypatch.setattr(partners, 'libraries_shared_with', libraries)
    app = FastAPI()
    app.state.principal = OWNER

    @app.middleware('http')
    async def sign_in(request: Request, call_next: Any) -> Any:
        request.state.principal = app.state.principal
        return await call_next(request)

    app.exception_handler(RequestRejectedError)(request_rejected_response)
    app.include_router(recipient.router, prefix='/curation')
    return TestClient(app)


def test_the_list_of_libraries_shared_with_me_is_never_stored_by_a_browser(
    recipient_client: TestClient,
) -> None:
    answer = recipient_client.get('/curation/shared/partners')
    assert answer.status_code == 200
    assert answer.headers['cache-control'] == 'no-store'
    assert answer.json() == {'partners': [], 'sentence': 'none yet'}


@pytest.mark.parametrize('kind', ['job', 'service'])
def test_a_job_or_service_key_is_no_recipient(
    recipient_client: TestClient, kind: Literal['job', 'service']
) -> None:
    cast('FastAPI', recipient_client.app).state.principal = Principal(
        kind=kind,
        scopes=frozenset(),
    )
    answer = recipient_client.get('/curation/shared/partners')
    assert answer.status_code == 404
    assert answer.json()['detail']['error'] == 'share_not_found'


# --- the database tier: pending the wave run -------------------------------------------------------------------


async def _owner_record(world: dict[str, Any]) -> Any:
    from src.services.projects.records import record_from_row
    from src.services.projects.store import get_row

    ((slug,),) = _sql(world['pg'], 'SELECT slug FROM projects WHERE id = %s', world['project'])
    return record_from_row(await get_row(slug))


def _own(world: dict[str, Any], conn: Any) -> int:
    """The person who owns the world's library."""
    from _accounts_rows import member
    from _people import named as named_person

    owner_key, _ = named_person(conn, 'The owner')
    member(conn, world['project'], owner_key)
    return owner_key


async def _as(owner_key: int, world: dict[str, Any], call: Any) -> Any:
    with bind_project(await _owner_record(world)), bind_user_actor(owner_key):
        return await call


async def refused_status(owner_key: int, world: dict[str, Any], call: Any) -> int:
    """The status a person who is not the library's owner is answered: the database refuses to bind them to
    the library (``not_a_member``, which a request maps to 404 ``project_not_found``), or the service says 404."""
    try:
        await _as(owner_key, world, call)
    except RequestRejectedError as exc:
        return exc.status_code
    except ProgrammingError as exc:
        if actor_refusal(exc) == 'not_a_member':
            return 404
        raise
    msg = 'the call was not refused'
    raise AssertionError(msg)


def _make(
    owner_key: int, world: dict[str, Any], who: str, details: str = 'keep', allow: bool = True
) -> Any:
    return partners.create_partner(
        world['project'],
        owner_key,
        PartnerCreate(user_id=who, details=details, allow_download=allow),
        AuditContext(actor_user_key=owner_key),
    )


async def _shared_order(world: dict[str, Any]) -> list[str]:
    """The library's photos and videos under ``where_media`` in the taken order (newest first, undated last), as the
    statement a page runs, read independently of the query builder."""
    from src.services.library.memories.eligibility import shared_eligibility

    async with async_session_factory()() as session:
        rule = await shared_eligibility(session, world['project'])
    where = ' AND '.join(rule.where_media)
    statement = text(
        'SELECT p.image_id FROM photo_state s JOIN photos p ON p.photo_key = s.photo_key '
        f'WHERE s.project_id = :p AND {where} '
        'ORDER BY s.taken_local DESC NULLS LAST, s.photo_key DESC'
    )
    async with async_session_factory()() as session, project_tx(session, world['project']):
        found = await session.execute(statement, {'p': world['project'], **rule.params})
        return [r[0].hex for r in found]


async def _partner_ids(scope: guard.ShareScope) -> list[str]:
    from src.services.sharing import views

    out: list[str] = []
    cursor = None
    while True:
        page = await views.photo_page(scope, cursor, 3, base='/curation/shared/partners/x')
        out.extend(p.image_id for p in page.photos)
        if page.next_cursor is None:
            return out
        cursor = page.next_cursor


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_partners_page_is_the_owners_library_under_where_shared_with_every_planted_kind_left_out(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    keys = world['keys']
    _sql(world['pg'], 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', keys[3])
    _sql(world['pg'], 'UPDATE photo_state SET archived = true WHERE photo_key = %s', keys[4])
    _sql(world['pg'], 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', keys[5])
    _sql(world['pg'], "UPDATE photo_state SET media_kind = 'video' WHERE photo_key = %s", keys[6])
    _sql(world['pg'], 'UPDATE photo_state SET taken_local = NULL WHERE photo_key = %s', keys[7])
    unprocessed = await add_june_photo(world, 9)
    await create_person_rule(world, 'block')  # Ana's photos: keys[0] and keys[1]
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id)))
    async with guard.partner_binding(made.partner_id, user_key=friend, method='GET') as scope:
        served = await _partner_ids(scope)
    expected = await _shared_order(world)
    assert served == expected
    assert set(served) == {world['ids'][keys[2]], world['ids'][keys[6]], world['ids'][keys[7]]}
    assert world['ids'][unprocessed] not in served


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_partner_page_carries_no_favourite_pick_or_person_and_no_owner_url(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    from src.services.sharing import views

    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    _sql(
        world['pg'],
        'UPDATE photo_state SET favourite = true WHERE photo_key = %s',
        world['keys'][2],
    )
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id)))
    base = partners.partner_base('/curation', made.partner_id)
    async with guard.partner_binding(made.partner_id, user_key=friend, method='GET') as scope:
        page = await views.photo_page(scope, None, 20, base=base)
        detail = await views.photo_detail(scope, page.photos[0].image_id, base=base)
    for model in (*page.photos, detail):
        fields = set(type(model).model_fields)
        assert (
            not {'favourite', 'favorite', 'pick', 'rating', 'note', 'faces', 'person_ids'} & fields
        )
        assert not any('/projects/' in str(v) for v in model.model_dump().values())
    assert detail.people == []


async def _sync_month_summary(world: dict[str, Any]) -> None:
    """The library's month summary as its writers keep it: the test changed ``photo_state`` by raw SQL, so the
    correcting deltas the library's own rebuild writes bring the summary back to what the rows say."""
    from src.db.repos.sum_compact import rebuild_tallies
    from src.domain.tallies import KIND_TIMELINE

    await rebuild_tallies(async_session_factory(), world['project'], kinds=(KIND_TIMELINE,))


async def _months_by_the_rule(world: dict[str, Any]) -> list[tuple[int, int, int]]:
    """The oracle: the dated photos and videos under ``where_media`` grouped by month in one pass over ``photo_state``."""
    from src.services.library.memories.eligibility import shared_eligibility

    async with async_session_factory()() as session:
        rule = await shared_eligibility(session, world['project'])
    where = ' AND '.join(rule.where_media)
    statement = text(
        "SELECT date_part('year', s.taken_local)::int, date_part('month', s.taken_local)::int, count(*) "
        f'FROM photo_state s WHERE s.project_id = :p AND s.taken_local IS NOT NULL AND {where} '
        'GROUP BY 1, 2 ORDER BY 1 DESC, 2 DESC'
    )
    async with async_session_factory()() as session, project_tx(session, world['project']):
        found = await session.execute(statement, {'p': world['project'], **rule.params})
        return [(int(y), int(m), int(n)) for y, m, n in found]


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_months_are_the_summary_less_every_kind_of_photo_the_share_rule_leaves_out(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    keys = world['keys']
    _sql(world['pg'], 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', keys[3])
    _sql(world['pg'], 'UPDATE photo_state SET archived = true WHERE photo_key = %s', keys[4])
    _sql(world['pg'], 'UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', keys[5])
    _sql(world['pg'], "UPDATE photo_state SET media_kind = 'video' WHERE photo_key = %s", keys[6])
    _sql(world['pg'], 'UPDATE photo_state SET taken_local = NULL WHERE photo_key = %s', keys[7])
    _sql(
        world['pg'],
        "UPDATE photo_state SET taken_local = '2019-07-04 12:00' WHERE photo_key = %s",
        keys[2],
    )
    await add_june_photo(world, 9)  # not yet checked for faces
    await create_person_rule(world, 'block')  # Ana's photos: keys[0] and keys[1]
    await _sync_month_summary(world)
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id)))
    async with guard.partner_binding(made.partner_id, user_key=friend, method='GET') as scope:
        page = await partners.library_of(scope, made.partner_id)
    got = [(m.year, m.month, m.count) for m in page.months]
    assert got == await _months_by_the_rule(world)
    assert (2019, 7, 1) in got
    assert sum(n for _y, _m, n in got) == 2  # keys[2] and the video keys[6]
    assert page.undated == 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_library_page_counts_and_months_are_under_where_media_and_include_videos(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    keys = world['keys']
    _sql(world['pg'], "UPDATE photo_state SET media_kind = 'video' WHERE photo_key = %s", keys[0])
    _sql(world['pg'], 'UPDATE photo_state SET hidden = true WHERE photo_key = %s', keys[1])
    _sql(world['pg'], 'UPDATE photo_state SET taken_local = NULL WHERE photo_key = %s', keys[2])
    await _sync_month_summary(world)
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id)))
    async with guard.partner_binding(made.partner_id, user_key=friend, method='GET') as scope:
        page = await partners.library_of(scope, made.partner_id)
    assert page.n_photos == MEMBERS + 2 - 1  # the video is shared, the hidden photo is not
    assert [(m.year, m.month, m.count) for m in page.months] == [(2019, 6, page.n_photos - 1)]
    assert page.undated == 1
    assert page.owner_name
    assert page.title == scope.project.display_name


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_ended_share_is_the_next_requests_404(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id)))
    async with guard.partner_binding(made.partner_id, user_key=friend, method='GET'):
        pass
    await _as(
        owner_key,
        world,
        partners.revoke_partner(
            world['project'], owner_key, made.partner_id, AuditContext(actor_user_key=owner_key)
        ),
    )
    with pytest.raises(RequestRejectedError) as caught:
        async with guard.partner_binding(made.partner_id, user_key=friend, method='GET'):
            pass
    assert (caught.value.status_code, caught.value.detail['error']) == (404, 'share_not_found')
    revoked = super_conn.execute(
        "SELECT count(*) FROM audit_events WHERE kind = 'partner_revoked'"
    ).fetchone()[0]
    assert revoked >= 1


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.parametrize('state', ['disabled', 'deleting'])
async def test_the_partner_of_a_disabled_or_deleting_owner_is_served_nothing(
    world: dict[str, Any], served_real: None, super_conn: Any, state: str
) -> None:
    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id)))
    super_conn.execute('UPDATE users SET state = %s WHERE user_key = %s', (state, owner_key))
    with pytest.raises(RequestRejectedError) as caught:
        async with guard.partner_binding(made.partner_id, user_key=friend, method='GET'):
            pass
    assert caught.value.status_code == 404
    listed = await partners.libraries_shared_with(friend)
    assert listed.partners == []
    assert listed.sentence


@pytest.mark.db
@pytest.mark.asyncio
async def test_only_the_libraries_owner_makes_edits_or_ends_a_partner_share(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    owner_key = _own(world, super_conn)
    _friend, friend_id = named(super_conn, 'Alex')
    other, _other_id = named(super_conn, 'Not the owner')
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id)))
    context = AuditContext(actor_user_key=other)
    for call in (
        partners.list_partners(world['project'], other),
        _make(other, world, str(friend_id)),
        partners.edit_partner(
            world['project'], other, made.partner_id, PartnerEdit(details='drop')
        ),
        partners.revoke_partner(world['project'], other, made.partner_id, context),
    ):
        assert await refused_status(other, world, call) == 404
    count = super_conn.execute(
        'SELECT count(*) FROM partner_shares WHERE project_id = %s', (world['project'],)
    ).fetchone()[0]
    assert count == 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_share_is_one_per_person_not_oneself_and_not_a_disabled_person(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    owner_key = _own(world, super_conn)
    _friend, friend_id = named(super_conn, 'Alex')
    _gone, gone_id = named(super_conn, 'Gone', state='disabled')
    owner_id = super_conn.execute(
        'SELECT id FROM users WHERE user_key = %s', (owner_key,)
    ).fetchone()[0]
    await _as(owner_key, world, _make(owner_key, world, str(friend_id)))
    outcomes = {}
    for label, who in (('again', friend_id), ('self', owner_id), ('disabled', gone_id)):
        with pytest.raises(RequestRejectedError) as caught:
            await _as(owner_key, world, _make(owner_key, world, str(who)))
        outcomes[label] = (caught.value.status_code, caught.value.detail['error'])
    assert outcomes == {
        'again': (409, 'name_conflict'),
        'self': (422, 'share_self'),
        'disabled': (422, 'share_unknown_user'),
    }


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_choices_can_be_changed_and_the_partner_reads_the_new_ones(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id), 'keep', True))
    edited = await _as(
        owner_key,
        world,
        partners.edit_partner(
            world['project'],
            owner_key,
            made.partner_id,
            PartnerEdit(details='strip', allow_download=False),
        ),
    )
    assert (edited.details, edited.allow_download, edited.display_name) == ('strip', False, 'Alex')
    async with guard.partner_binding(made.partner_id, user_key=friend, method='GET') as scope:
        assert (scope.details, scope.allow_download, scope.role) == ('strip', False, PARTNER)
    listed = await _as(owner_key, world, partners.list_partners(world['project'], owner_key))
    assert [(p.partner_id, p.details) for p in listed.partners] == [(made.partner_id, 'strip')]


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_partner_share_has_no_plate_text_until_its_owner_turns_the_switch_on(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id), 'keep', True))
    assert made.include_plate_text is False
    async with guard.partner_binding(made.partner_id, user_key=friend, method='GET') as scope:
        assert scope.include_plate_text is False
    on = await _as(
        owner_key,
        world,
        partners.edit_partner(
            world['project'], owner_key, made.partner_id, PartnerEdit(include_plate_text=True)
        ),
    )
    assert (on.include_plate_text, on.details, on.allow_download) == (True, 'keep', True)
    async with guard.partner_binding(made.partner_id, user_key=friend, method='GET') as scope:
        assert scope.include_plate_text is True
    other = await _as(
        owner_key,
        world,
        partners.edit_partner(
            world['project'], owner_key, made.partner_id, PartnerEdit(allow_download=False)
        ),
    )
    assert other.include_plate_text is True, 'an edit that does not send the switch leaves it'


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_partner_is_told_by_email_once_and_the_share_is_audited(
    world: dict[str, Any],
    served_real: None,
    super_conn: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(outbox, 'email_enabled', mail_enabled)
    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id)))
    rows = super_conn.execute(
        'SELECT user_key, kind, payload, dedupe_key FROM notification_outbox'
    ).fetchall()
    assert [(r[0], r[1], r[3]) for r in rows] == [
        (friend, 'partner_added', f'partner_added:{made.partner_id}')
    ]
    assert rows[0][2]['partner_id'] == made.partner_id
    assert set(rows[0][2]) == {'partner_id', 'owner'}
    audit_rows = super_conn.execute(
        "SELECT subject_user_key, detail FROM audit_events WHERE kind = 'partner_added' AND project_id = %s",
        (world['project'],),
    ).fetchall()
    assert [(r[0], r[1]) for r in audit_rows] == [(owner_key, {'partner_id': made.partner_id})]


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_refused_share_leaves_no_email_and_no_audit_row(
    world: dict[str, Any],
    served_real: None,
    super_conn: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(outbox, 'email_enabled', mail_enabled)
    owner_key = _own(world, super_conn)
    _friend, friend_id = named(super_conn, 'Alex')
    _sql(
        world['pg'],
        "INSERT INTO project_settings (project_id, location_policy, updated_by) VALUES (%s, 'drop', 'test') "
        "ON CONFLICT (project_id) DO UPDATE SET location_policy = 'drop'",
        world['project'],
    )
    with pytest.raises(RequestRejectedError):
        await _as(owner_key, world, _make(owner_key, world, str(friend_id), 'keep'))
    assert (
        super_conn.execute(
            'SELECT count(*) FROM notification_outbox WHERE user_key = %s', (_friend,)
        ).fetchone()[0]
        == 0
    )
    assert (
        super_conn.execute(
            "SELECT count(*) FROM audit_events WHERE kind = 'partner_added' AND project_id = %s",
            (world['project'],),
        ).fetchone()[0]
        == 0
    )
    assert (
        super_conn.execute(
            'SELECT count(*) FROM partner_shares WHERE project_id = %s', (world['project'],)
        ).fetchone()[0]
        == 0
    )


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_list_of_libraries_shared_with_a_person_holds_each_live_share_once(
    world: dict[str, Any], served_real: None, super_conn: Any
) -> None:
    owner_key = _own(world, super_conn)
    friend, friend_id = named(super_conn, 'Alex')
    stranger, _ = named(super_conn, 'Stranger')
    made = await _as(owner_key, world, _make(owner_key, world, str(friend_id), 'coarse', False))
    mine = await partners.libraries_shared_with(friend)
    assert [(p.partner_id, p.details, p.allow_download) for p in mine.partners] == [
        (made.partner_id, 'coarse', False)
    ]
    assert mine.sentence is None
    nobody = await partners.libraries_shared_with(stranger)
    assert nobody.partners == []
    assert nobody.sentence
