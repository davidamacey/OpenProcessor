"""The routes of user groups and the people directory, with the services replaced (chapter 15, lane L-UG):
the words, the statuses, the wire and the limiter of the people search."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.auth import Principal, require_session
from src.domain.access import RATE_LIMITS
from src.domain.share_words import GROUP_REFUSAL_WORDS, MAX_GROUPS_PER_PERSON
from src.routers.curation.sharing import account
from src.schemas.curation.sharing import MAX_GROUP_MEMBERS
from src.services.accounts import AccountRefusalError, rate_limits
from src.services.sharing import directory, groups


ME = Principal(kind='user', scopes=frozenset(), user_key=7, user_id=uuid.uuid4(), session_key=1)


class _Calls:
    def __init__(self) -> None:
        self.limited: list[tuple[str, tuple[str, ...]]] = []
        self.search: list[str] = []


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    seen = _Calls()

    async def count(name: str, *identifiers: str, context: Any) -> None:
        seen.limited.append((name, identifiers))
        if identifiers == ('429',):
            raise AccountRefusalError(429, 'too_many_attempts', retry_after=3)

    async def search(query: str) -> list[directory.Pick]:
        seen.search.append(query)
        if len(query.strip()) < 2:
            raise directory.PeopleRequestError('query_too_short')
        return [directory.Pick(1, uuid.UUID(int=1), 'Sam', 's***@example.org')]

    monkeypatch.setattr(rate_limits, 'count', count)
    monkeypatch.setattr(directory, 'search', search)
    return seen


@pytest.fixture
def app(calls: _Calls) -> FastAPI:
    made = FastAPI()
    made.include_router(account.router, prefix='/curation')
    made.dependency_overrides[require_session] = lambda: ME
    return made


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def test_the_people_search_is_counted_per_person_and_answers_names_and_hints_only(
    client: TestClient, calls: _Calls
) -> None:
    answer = client.get('/curation/account/people', params={'q': 'Sa'})
    assert answer.status_code == 200
    assert answer.json() == {
        'picks': [
            {
                'user_id': str(uuid.UUID(int=1)),
                'display_name': 'Sam',
                'address_hint': 's***@example.org',
            }
        ]
    }
    assert calls.limited == [('people_search_person', ('7',))]
    assert 'people_search_person' in RATE_LIMITS


def test_a_search_of_one_character_is_refused_with_its_sentence(client: TestClient) -> None:
    answer = client.get('/curation/account/people', params={'q': ' S '})
    assert answer.status_code == 422
    detail = answer.json()['detail']
    assert detail['error'] == 'validation_failed'
    assert detail['message'] == GROUP_REFUSAL_WORDS['query_too_short']


def test_a_search_over_the_limit_is_the_limiters_429(
    app: FastAPI, client: TestClient, calls: _Calls
) -> None:
    def other(_p: Principal = ME) -> Principal:
        return Principal(kind='user', scopes=frozenset(), user_key=429, session_key=1)

    app.dependency_overrides[require_session] = other
    with pytest.raises(AccountRefusalError) as refused:
        client.get('/curation/account/people', params={'q': 'Sam'})
    assert refused.value.status == 429
    assert calls.search == []


@pytest.mark.parametrize(
    ('code', 'status', 'error'),
    [
        ('group_not_found', 404, 'not_found'),
        ('group_name_taken', 409, 'name_conflict'),
        ('group_full', 422, 'validation_failed'),
        ('too_many_groups', 409, 'validation_failed'),
        ('unknown_member', 422, 'share_unknown_user'),
    ],
)
def test_every_group_refusal_is_a_served_sentence_with_its_limits_filled_in(
    code: str, status: int, error: str, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def refuse(*_args: Any) -> None:
        raise groups.GroupRequestError(code)

    monkeypatch.setattr(groups, 'delete_group', refuse)
    answer = client.delete(f'/curation/account/groups/{uuid.uuid4()}')
    assert answer.status_code == status
    detail = answer.json()['detail']
    assert detail['error'] == error
    assert detail['message'] == GROUP_REFUSAL_WORDS[code].format(
        members=MAX_GROUP_MEMBERS, groups=MAX_GROUPS_PER_PERSON
    )
    assert '{' not in detail['message']


def test_a_group_wire_has_its_people_sorted_counted_and_dated(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datetime as dt

    view = groups.GroupView(
        uuid.UUID(int=9),
        'Family',
        dt.datetime(2026, 12, 1, 9, 30, tzinfo=dt.UTC),
        [directory.Pick(1, uuid.UUID(int=1), 'Mum', 'm***@example.org')],
    )

    async def listed(user_key: int) -> list[groups.GroupView]:
        assert user_key == 7
        return [view]

    monkeypatch.setattr(groups, 'list_groups', listed)
    body = client.get('/curation/account/groups').json()
    assert body == {
        'groups': [
            {
                'group_id': str(uuid.UUID(int=9)),
                'name': 'Family',
                'n_members': 1,
                'members': [
                    {
                        'user_id': str(uuid.UUID(int=1)),
                        'display_name': 'Mum',
                        'address_hint': 'm***@example.org',
                    }
                ],
                'created_at': '2026-12-01T09:30:00Z',
            }
        ]
    }
