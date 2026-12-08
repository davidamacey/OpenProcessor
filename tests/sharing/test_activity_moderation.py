"""The owner's moderation route of an album share's activity (chapter 15, ``DELETE {L}/albums/{album_id}/share/
activity/{activity_id}``), through the real routers, tables and guard.

Database tier (``-m db``, pending the wave run). The recipient's own delete is ``test_activity``'s; this is the
owner's: any line goes, a person who is not the owner gets the one 404 (the route is a member route), and an
album that is not shared or a line that is not there answers 404.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from test_album_roles import Roles, as_person, code_of, make_client, slug_of, wire_album


if TYPE_CHECKING:
    from _share_world import Shared
    from fastapi.testclient import TestClient

pytestmark = [pytest.mark.db]


@pytest.fixture
def roles(shared: Shared) -> Roles:
    return Roles(shared)


@pytest.fixture
def client(shared: Shared, api_async_engine: None, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    return make_client(shared, monkeypatch)


def _moderation(shared: Shared, activity_id: str) -> str:
    return f'/curation/projects/{slug_of(shared)}/library/albums/{wire_album(shared)}/share/activity/{activity_id}'


def _say(client: TestClient, shared: Shared, user: int, body: str) -> str:
    sent = client.post(
        f'/curation/shared/albums/{shared.share_id}/activity',
        json={'body': body},
        headers=as_person(user),
    )
    assert sent.status_code == 201, sent.text
    return str(sent.json()['activity_id'])


def _lines(shared: Shared) -> list[Any]:
    return shared.conn.execute(
        'SELECT body FROM share_activity WHERE share_key = %s ORDER BY activity_key',
        (shared.lib.share,),
    ).fetchall()


def test_the_owner_deletes_any_line_of_their_albums_share(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    hers = _say(client, shared, roles.contributor, 'hers')
    his = _say(client, shared, roles.viewer, 'his')
    for line in (hers, his):
        gone = client.delete(_moderation(shared, line), headers=as_person(shared.lib.owner))
        assert gone.status_code == 204, gone.text
    assert _lines(shared) == []


def test_a_line_that_is_not_there_and_a_malformed_id_answer_404(
    client: TestClient, shared: Shared
) -> None:
    owner = as_person(shared.lib.owner)
    for line in (str(uuid.uuid4()), 'not-an-id'):
        answer = client.delete(_moderation(shared, line), headers=owner)
        assert (answer.status_code, code_of(answer)) == (404, 'share_not_found')


def test_a_person_who_is_not_the_owner_cannot_use_the_route_and_the_line_stays(
    client: TestClient, shared: Shared, roles: Roles
) -> None:
    line = _say(client, shared, roles.viewer, 'mine')
    for user in (roles.viewer, roles.contributor, roles.editor, roles.stranger):
        refused = client.delete(_moderation(shared, line), headers=as_person(user))
        assert (refused.status_code, code_of(refused)) == (404, 'project_not_found'), user
    assert [r[0] for r in _lines(shared)] == ['mine']


def test_an_album_that_is_not_shared_answers_404(client: TestClient, shared: Shared) -> None:
    line = str(uuid.uuid4())
    shared.sql('DELETE FROM album_shares WHERE share_key = %s', shared.lib.share)
    gone = client.delete(_moderation(shared, line), headers=as_person(shared.lib.owner))
    assert (gone.status_code, code_of(gone)) == (404, 'share_not_found')
