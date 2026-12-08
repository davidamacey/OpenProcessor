"""The unsubscribe routes of an email: the one-click ``POST`` of RFC 8058 answers 200 with no redirect, and an
unknown token answers it exactly as a known one does; the confirmation ``GET`` answers the one 404."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.routers.curation.sharing import account
from src.schemas.curation.sharing_account import UnsubscribeView
from src.services.sharing.email import prefs


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, list[str]]:
    seen: list[str] = []

    async def unsubscribe(token: str) -> None:
        seen.append(token)

    async def view_of(token: str) -> UnsubscribeView | None:
        if token != 'known':
            return None
        return UnsubscribeView(
            kind='photos_added', label='Photos added', sentence='Stop these emails?'
        )

    monkeypatch.setattr(prefs, 'unsubscribe', unsubscribe)
    monkeypatch.setattr(prefs, 'view_of', view_of)
    app = FastAPI()
    app.include_router(account.notifications_router, prefix='/curation')
    return TestClient(app, follow_redirects=False), seen


def test_the_one_click_post_answers_200_with_no_redirect_and_no_body(
    client: tuple[TestClient, list[str]],
) -> None:
    test_client, seen = client
    answer = test_client.post(
        '/curation/notifications/unsubscribe/known', data={'List-Unsubscribe': 'One-Click'}
    )
    assert answer.status_code == 200
    assert answer.content == b''
    assert 'location' not in answer.headers
    assert seen == ['known']


def test_an_unknown_token_answers_the_post_as_a_known_one_does(
    client: tuple[TestClient, list[str]],
) -> None:
    test_client, _ = client
    known = test_client.post('/curation/notifications/unsubscribe/known')
    unknown = test_client.post('/curation/notifications/unsubscribe/nobody')
    assert (unknown.status_code, unknown.content, dict(unknown.headers)) == (
        known.status_code,
        known.content,
        dict(known.headers),
    )


def test_the_confirmation_get_names_the_kind_and_an_unknown_token_is_the_one_404(
    client: tuple[TestClient, list[str]],
) -> None:
    test_client, _ = client
    found: Any = test_client.get('/curation/notifications/unsubscribe/known')
    assert found.status_code == 200
    assert found.json()['kind'] == 'photos_added'
    missing = test_client.get('/curation/notifications/unsubscribe/nobody')
    assert missing.status_code == 404
