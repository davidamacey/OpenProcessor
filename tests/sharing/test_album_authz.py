"""Every route lane L-AL added to the access tables, called as every principal of the gate row (chapter 15
INTERFACE section 12).

Database tier (``-m db``, pending the wave run). The rows are read from the real tables (``ROUTE_ACCESS``,
``ROUTE_ROLES``): the test walks the routes of the two routers that sit in them, calls each as anonymous, as
each role (direct and through a group), as a person with no share, as the library's owner, as an admin who is
not the owner, as a person of another library and as API keys (a disabled person never gets past the real sign-in: 401 before
any route, and ``test_guard`` proves the guard also refuses one), and compares
every answer with what the tables say. An allowed caller of a route that would destroy the share is not called
(``test_album_roles`` does that); every refusal is.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest
from _accounts_rows import person
from _sharing_rows import group, group_member, library
from test_album_roles import USER, Roles, as_person, make_client, slug_of, wire_album

from src.domain.share_roles import ROUTE_ROLES
from src.domain.share_words import CONTRIBUTOR, EDITOR, VIEWER
from src.routers._access import ROUTE_ACCESS


if TYPE_CHECKING:
    from _share_world import Shared
    from fastapi.testclient import TestClient

pytestmark = [pytest.mark.db]

RANK = {VIEWER: 1, CONTRIBUTOR: 2, EDITOR: 3}
PAST_THE_GUARD = frozenset({200, 201, 202, 204, 400, 409, 413, 415, 422})
PICTURES = ('thumbnail', 'preview', 'full', 'download')
VIDEO_READS = ('file', 'download', 'playback')
DESTRUCTIVE = frozenset({'DELETE .../share', 'DELETE .../membership'})


@dataclass(frozen=True)
class Who:
    name: str
    headers: dict[str, str]
    role: str | None = None
    owner: bool = False
    anonymous: bool = False
    limited: bool = False
    read_key: bool = False


@dataclass(frozen=True)
class Cell:
    key: str
    method: str
    url: str
    body: dict[str, Any] | None
    klass: str
    least: str
    picture: bool = False


def principals(shared: Shared, roles: Roles) -> list[Who]:
    conn = shared.conn
    member = person(conn)
    team = group(conn, shared.lib.owner, 'Family')
    group_member(conn, team, member)
    conn.execute(
        'INSERT INTO share_grants (project_id, share_key, grantee_group_key, role) VALUES (%s, %s, %s, %s)',
        (shared.lib.project, shared.lib.share, team, VIEWER),
    )
    admin = person(conn, role='admin')
    elsewhere = library(conn, 'elsewhere').owner
    read_only = 'library.read'
    other_library = str(uuid.uuid4())
    return [
        Who('anonymous', {}, anonymous=True),
        Who('viewer', as_person(roles.viewer), VIEWER),
        Who('contributor', as_person(roles.contributor), CONTRIBUTOR),
        Who('editor', as_person(roles.editor), EDITOR),
        Who('group member', as_person(member), VIEWER),
        Who('no share', as_person(roles.stranger)),
        Who('owner', as_person(shared.lib.owner), owner=True),
        Who('admin, not the owner', {**as_person(admin), 'x-test-admin': '1'}),
        Who('person of another library', as_person(elsewhere)),
        Who(
            'editor key, read scope',
            {**as_person(roles.editor), 'x-test-key': read_only},
            EDITOR,
            read_key=True,
        ),
        Who(
            'owner key, read scope',
            {**as_person(shared.lib.owner), 'x-test-key': read_only},
            owner=True,
            read_key=True,
        ),
        Who(
            'editor key limited to one library',
            {
                **as_person(roles.editor),
                'x-test-key': f'library.read+library.write,{other_library}',
            },
            EDITOR,
            limited=True,
        ),
    ]


def cells(shared: Shared) -> list[Cell]:
    root = f'/curation/projects/{slug_of(shared)}/library'
    album = f'{root}/albums/{wire_album(shared)}/share'
    some = str(uuid.uuid4())
    got = f'/curation/shared/albums/{shared.share_id}'
    photo = f'{got}/photos/{shared.ids([0])[0]}'
    video = f'{got}/videos/{shared.ids([0])[0]}'
    member = [
        ('GET', f'{root}/shares/choices', None, 'GET {L}/shares/choices'),
        ('GET', album, None, 'GET .../share'),
        (
            'PUT',
            album,
            {'details': 'coarse', 'allow_download': True, 'comments_enabled': True},
            'PUT .../share',
        ),
        ('POST', f'{album}/grants', {'user_id': some, 'role': VIEWER}, 'POST .../grants'),
        ('PATCH', f'{album}/grants/{some}', {'role': EDITOR}, 'PATCH .../grants/{grant_id}'),
        ('DELETE', f'{album}/grants/{some}', None, 'DELETE .../grants/{grant_id}'),
        ('DELETE', album, None, 'DELETE .../share'),
    ]
    shared_rows = [
        ('GET', '/curation/shared', None, VIEWER, 'GET {R}', False),
        ('GET', got, None, VIEWER, 'GET .../albums/{share_id}', False),
        ('GET', f'{got}/photos', None, VIEWER, 'GET .../photos', False),
        ('GET', photo, None, VIEWER, 'GET .../photos/{image_id}', False),
        *(('GET', f'{photo}/{kind}', None, VIEWER, f'GET .../{kind}', True) for kind in PICTURES),
        *(
            ('GET', f'{video}/{kind}', None, VIEWER, f'GET .../videos/{{image_id}}/{kind}', True)
            for kind in VIDEO_READS
        ),
        (
            'PATCH',
            got,
            {'title': 'x', 'expected_revision': 999},
            EDITOR,
            'PATCH .../albums/{share_id}',
            False,
        ),
        (
            'PUT',
            f'{got}/order',
            {'image_ids': [shared.ids([0])[0]], 'after_image_id': None, 'expected_revision': 999},
            EDITOR,
            'PUT .../order',
            False,
        ),
        (
            'DELETE',
            f'{got}/photos',
            {'image_ids': [uuid.uuid4().hex]},
            CONTRIBUTOR,
            'DELETE .../photos',
            False,
        ),
        ('DELETE', f'{got}/membership', None, VIEWER, 'DELETE .../membership', False),
    ]
    return [
        *(Cell(label, m, u, b, 'member', 'owner') for m, u, b, label in member),
        *(Cell(label, m, u, b, 'shared', least, pic) for m, u, b, least, label, pic in shared_rows),
    ]


def expected(cell: Cell, who: Who) -> tuple[int, str] | None:
    """``None`` for a caller the tables let through; else the status and code of the refusal."""
    if who.anonymous:
        return 401, 'not_signed_in'
    if who.limited and cell.klass == 'shared':
        return 403, 'scope_missing'
    if who.read_key and cell.method != 'GET':
        return 403, 'scope_missing'
    if cell.klass == 'member':
        return None if who.owner else (404, 'project_not_found')
    if cell.url == '/curation/shared':
        return None
    if who.role is None:
        return 404, 'share_not_found'
    if RANK[who.role] >= RANK[cell.least]:
        return None
    return 403, 'share_role_missing'


def code_of(answer: Any) -> str | None:
    body = (
        answer.json()
        if answer.headers.get('content-type', '').startswith('application/json')
        else {}
    )
    detail = body.get('detail') if isinstance(body, dict) else None
    return detail.get('error') if isinstance(detail, dict) else None


def test_the_cells_are_exactly_the_routes_this_lane_put_in_the_tables(shared: Shared) -> None:
    """A route this lane adds without a cell fails here, and so does a cell for a route that is in no table."""
    mine = {(c.method, _generic(c.url)) for c in cells(shared)}
    ours = {
        key
        for key in ROUTE_ACCESS
        if (
            key[1].startswith('/curation/shared')
            or '/albums/{album_id}/share' in key[1]
            or key[1].endswith('/shares/choices')
        )
        and '/activity' not in key[1]
        and '/copy' not in key[1]
        and '/partners' not in key[1]
    }
    assert mine == ours
    assert {k for k in ROUTE_ROLES if k in ours} == {k for k in ours if ROUTE_ACCESS[k] == 'shared'}


def _generic(url: str) -> str:
    """A cell's address as the table writes it."""
    import re

    url = re.sub(r'/projects/[^/]+/', '/projects/{project}/', url)
    url = re.sub(r'/albums/[0-9a-f-]{36}/share', '/albums/{album_id}/share', url)
    url = re.sub(r'/grants/[0-9a-f-]{36}', '/grants/{grant_id}', url)
    url = re.sub(r'/shared/albums/[0-9a-f-]{36}', '/shared/albums/{share_id}', url)
    url = re.sub(r'/photos/[0-9a-f]{32}', '/photos/{image_id}', url)
    return re.sub(r'/videos/[0-9a-f]{32}', '/videos/{image_id}', url)


def test_every_route_answers_every_principal_as_the_tables_say(
    shared: Shared, api_async_engine: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    client: TestClient = make_client(shared, monkeypatch)
    roles = Roles(shared)
    who_all = principals(shared, roles)
    wrong: list[str] = []
    called = 0
    for cell in cells(shared):
        for who in who_all:
            want = expected(cell, who)
            if want is None and cell.key in DESTRUCTIVE:
                continue
            answer = client.request(cell.method, cell.url, json=cell.body, headers=who.headers)
            called += 1
            got = (answer.status_code, code_of(answer))
            if want is not None:
                good = got == want
            elif cell.picture:
                good = answer.status_code not in (401, 403)
            else:
                good = answer.status_code in PAST_THE_GUARD or got == (404, 'not_found')
            if not good:
                wrong.append(f'{cell.key} as {who.name}: {got}, wanted {want or "past the guard"}')
    assert called > 150
    assert wrong == []
    assert USER in who_all[1].headers


def test_the_least_role_of_a_route_is_the_one_the_card_names() -> None:
    least = {key: role for key, role in ROUTE_ROLES.items() if '/shared' in key[1]}
    assert least[('PATCH', '/curation/shared/albums/{share_id}')] == EDITOR
    assert least[('PUT', '/curation/shared/albums/{share_id}/order')] == EDITOR
    assert least[('DELETE', '/curation/shared/albums/{share_id}/photos')] == CONTRIBUTOR
    assert least[('DELETE', '/curation/shared/albums/{share_id}/membership')] == VIEWER
    assert least[('GET', '/curation/shared/albums/{share_id}/photos')] == VIEWER
