"""Comments, likes and the activity list of a shared album (chapter 15, lane L-AC).

Offline: the text rule (the 30 crafted inputs of the EK15 kit), the service over a faked transaction, the routes
over a faked service, the statements of the list and its merge and cursor. The database cases (``-m db``, pending
the wave run) share the eight-photo library, read and write as the application role through the guard, and check
who may do what, what a photo that leaves the share takes with it, and the owner's email row.
"""

from __future__ import annotations

import datetime as dt
import unicodedata
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from scripts.bench._share_rows_roles import CRAFTED
from src.core.auth import Principal, current_principal
from src.core.exceptions import RequestRejectedError
from src.db.repos import share_activity as repo
from src.db.repos.photo_reads import PictureRef
from src.domain.share_words import BIDI_CONTROLS, COMMENTS_OFF_WORDS
from src.routers.curation.sharing import recipient
from src.routers.curation.sharing.scopes import album_scope
from src.schemas.curation.sharing import MAX_COMMENT
from src.services.curation.list_cursor import CursorError, decode_cursor_state
from src.services.sharing import activity, credentials, guard, views


if TYPE_CHECKING:
    from collections.abc import Iterator

OWNER, ME, OTHER = 1, 2, 3
SHARE_ID = str(uuid.uuid4())
IMAGE = uuid.uuid4().hex
KEY = 'aaaaaaaaaaaa'
UNSHARED = uuid.uuid4().hex
NOW = dt.datetime(2026, 12, 3, 10, 0, tzinfo=dt.UTC)
BASE = f'/curation/shared/albums/{SHARE_ID}'


def _refusal(exc: pytest.ExceptionInfo[RequestRejectedError]) -> tuple[int, str]:
    return exc.value.status_code, exc.value.detail['error']


# --- the text of a comment -----------------------------------------------------------------------------------


def test_the_30_crafted_inputs_are_stored_as_the_text_sent_or_refused_with_a_reason() -> None:
    assert len(CRAFTED) == 30
    stored = refused = 0
    for sent in CRAFTED:
        if len(sent) > MAX_COMMENT or BIDI_CONTROLS & set(sent):
            with pytest.raises(RequestRejectedError) as exc:
                activity.clean_comment(sent)
            assert _refusal(exc) == (422, 'share_comment_refused')
            refused += 1
        else:
            assert unicodedata.normalize('NFC', sent) == sent
            assert (
                activity.clean_comment(sent) == sent
            )  # markup is only text: nothing is escaped or cut
            stored += 1
    assert (stored, refused) == (25, 5)  # two too long, three with an override or isolate


def test_a_comment_is_stored_in_nfc_and_its_length_is_counted_after_it() -> None:
    assert activity.clean_comment('é') == 'é'
    assert activity.clean_comment('é' * MAX_COMMENT) == 'é' * MAX_COMMENT
    assert activity.clean_comment('a' * MAX_COMMENT) == 'a' * MAX_COMMENT
    for bad in ('', 'a' * (MAX_COMMENT + 1)):
        with pytest.raises(RequestRejectedError) as exc:
            activity.clean_comment(bad)
        assert exc.value.detail['message'] == f'A comment is 1 to {MAX_COMMENT} characters.'


@pytest.mark.parametrize('char', ['\x00', '\x07', '\x1b', '\x7f', '\t', '\x85', '\ud800'])
def test_a_control_character_that_is_not_a_line_break_is_refused(char: str) -> None:
    with pytest.raises(RequestRejectedError) as exc:
        activity.clean_comment(f'a{char}b')
    assert _refusal(exc) == (422, 'share_comment_refused')
    assert 'nothing else that does not show' in exc.value.detail['message']


def test_line_breaks_and_emoji_are_kept() -> None:
    sent = 'one\ntwo\r\nthree \U0001f600 \u200f\u200e'
    assert activity.clean_comment(sent) == sent


@pytest.mark.parametrize('char', sorted(BIDI_CONTROLS))
def test_every_direction_override_embedding_and_isolate_is_refused(char: str) -> None:
    with pytest.raises(RequestRejectedError) as exc:
        activity.clean_comment(f'a{char}b')
    assert 'direction' in exc.value.detail['message']


# --- the service, over a faked transaction ----------------------------------------------------------------------


class _Seen(SimpleNamespace):
    pass


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> _Seen:
    log = _Seen(
        comments=[], likes=[], deletes=[], mail=[], photos=[], owner=OWNER, like_new=True, gone=True
    )

    @asynccontextmanager
    async def write(scope: Any) -> Any:
        yield 'session'

    async def shared_photo_key(session: Any, scope: Any, image_id: str) -> int:
        log.photos.append(image_id)
        if image_id == UNSHARED:
            raise guard.not_found('photo_not_shared')
        return 77

    async def owner_key_of(session: Any, project: Any) -> int | None:
        return log.owner

    async def pin_pictures(session: Any, keys: Any) -> dict[int, PictureRef]:
        return {k: PictureRef(IMAGE, KEY) for k in keys}

    async def insert_comment(*args: Any) -> repo.Written:
        log.comments.append(args[1:])
        return repo.Written(10, uuid.UUID(int=10), NOW)

    async def insert_like(*args: Any) -> tuple[repo.Written, bool]:
        log.likes.append(args[1:])
        return repo.Written(11, uuid.UUID(int=11), NOW), log.like_new

    async def delete_activity(
        session: Any, share: int, wanted: uuid.UUID, me: int, *, owner: bool
    ) -> bool:
        log.deletes.append((share, wanted, me, owner))
        return log.gone

    async def enqueue(
        session: Any, user_key: int, kind: str, payload: dict[str, Any], dedupe: str
    ) -> bool:
        log.mail.append((user_key, kind, payload, dedupe))
        return True

    async def display_names(keys: Any) -> dict[int, str]:
        return {OWNER: 'Sam', ME: 'Alice', OTHER: 'Bob'}

    monkeypatch.setattr(activity, '_write', write)
    monkeypatch.setattr(views, 'shared_photo_key', shared_photo_key)
    monkeypatch.setattr(activity, 'owner_key_of', owner_key_of)
    monkeypatch.setattr(activity, 'pin_pictures', pin_pictures)
    monkeypatch.setattr(repo, 'insert_comment', insert_comment)
    monkeypatch.setattr(repo, 'insert_like', insert_like)
    monkeypatch.setattr(repo, 'delete_activity', delete_activity)
    monkeypatch.setattr(activity, 'enqueue', enqueue)
    monkeypatch.setattr(credentials, 'display_names', display_names)
    return log


def _scope(*, comments: bool = True) -> Any:
    return SimpleNamespace(
        source=guard.AlbumSource(5, 9),
        comments_enabled=comments,
        project_id=uuid.UUID(int=1),
        rule=None,
    )


async def _comment(
    scope: Any, body: str = 'What a day!', image: str | None = IMAGE, person: int = ME
) -> Any:
    return await activity.post_comment(
        scope,
        person=person,
        person_id=uuid.UUID(int=person),
        share_id=SHARE_ID,
        body=body,
        image_id=image,
        base=BASE,
    )


@pytest.mark.asyncio
async def test_a_comment_on_a_photo_needs_the_photo_shared_now_and_tells_the_owner_once(
    seen: _Seen,
) -> None:
    item = await _comment(_scope())
    assert seen.photos == [IMAGE]
    assert seen.comments == [(uuid.UUID(int=1), 5, 77, ME, 'What a day!')]
    assert seen.mail == [
        (
            OWNER,
            'comment_added',
            {'share_id': SHARE_ID, 'author': str(uuid.UUID(int=ME))},
            f'comment_added:{uuid.UUID(int=10)}',
        )
    ]
    assert 'What a day' not in str(seen.mail)  # an email holds ids and counts, never the text
    assert (item.kind, item.body, item.sentence, item.can_delete) == (
        'comment',
        'What a day!',
        'Alice commented',
        True,
    )
    assert item.image_id == IMAGE
    assert item.thumbnail_url == f'{BASE}/photos/{IMAGE}/thumbnail?c={KEY}'
    assert item.author.model_dump() == {'name': 'Alice', 'kind': 'person'}


@pytest.mark.asyncio
async def test_a_comment_on_the_album_checks_no_photo(seen: _Seen) -> None:
    item = await _comment(_scope(), image=None)
    assert seen.photos == []
    assert seen.comments[0][2] is None
    assert (item.image_id, item.thumbnail_url) == (None, None)


@pytest.mark.asyncio
async def test_the_owner_commenting_on_their_own_album_sends_themselves_nothing(
    seen: _Seen,
) -> None:
    item = await _comment(_scope(), person=OWNER)
    assert seen.mail == []
    assert item.author.kind == 'owner'


@pytest.mark.asyncio
async def test_a_comment_on_a_photo_that_is_not_shared_is_the_one_404_and_writes_nothing(
    seen: _Seen,
) -> None:
    with pytest.raises(RequestRejectedError) as exc:
        await _comment(_scope(), image=UNSHARED)
    assert _refusal(exc) == (404, 'share_not_found')
    assert (seen.comments, seen.mail) == ([], [])


@pytest.mark.asyncio
async def test_comments_off_refuses_a_new_comment_before_it_reads_or_writes_anything(
    seen: _Seen,
) -> None:
    with pytest.raises(RequestRejectedError) as exc:
        await _comment(_scope(comments=False))
    assert _refusal(exc) == (403, 'share_comment_refused')
    assert exc.value.detail['message'] == COMMENTS_OFF_WORDS
    assert (seen.photos, seen.comments, seen.mail) == ([], [], [])


@pytest.mark.asyncio
async def test_a_refused_text_writes_nothing(seen: _Seen) -> None:
    with pytest.raises(RequestRejectedError):
        await _comment(_scope(), body='\u202eevil.exe')
    assert (seen.comments, seen.mail) == ([], [])


@pytest.mark.asyncio
async def test_a_like_is_new_the_first_time_and_the_second_answers_the_first(seen: _Seen) -> None:
    first, created = await activity.post_like(
        _scope(comments=False), person=ME, image_id=IMAGE, base=BASE
    )
    assert created
    assert first.kind == 'like'
    assert first.sentence == 'Alice liked a photo'
    seen.like_new = False
    again, created = await activity.post_like(_scope(), person=ME, image_id=IMAGE, base=BASE)
    assert not created
    assert again.activity_id == first.activity_id
    assert seen.mail == []  # a like sends no email, and comments being off does not stop it


@pytest.mark.asyncio
async def test_a_like_of_a_photo_that_is_not_shared_is_the_one_404(seen: _Seen) -> None:
    with pytest.raises(RequestRejectedError) as exc:
        await activity.post_like(_scope(), person=ME, image_id=UNSHARED, base=BASE)
    assert _refusal(exc) == (404, 'share_not_found')
    assert seen.likes == []


@pytest.mark.asyncio
async def test_delete_passes_whether_the_person_owns_the_library_and_refuses_what_is_not_theirs(
    seen: _Seen,
) -> None:
    wanted = uuid.UUID(int=10)
    await activity.delete_activity(_scope(), person=ME, activity_id=wanted.hex)
    await activity.delete_activity(_scope(), person=OWNER, activity_id=wanted.hex)
    assert seen.deletes == [(5, wanted, ME, False), (5, wanted, OWNER, True)]
    seen.gone = False
    for bad in (wanted.hex, 'not-an-id'):
        with pytest.raises(RequestRejectedError) as exc:
            await activity.delete_activity(_scope(), person=OTHER, activity_id=bad)
        assert _refusal(exc) == (404, 'share_not_found')


@pytest.mark.asyncio
async def test_a_share_that_is_not_an_album_has_no_activity(seen: _Seen) -> None:
    other = SimpleNamespace(
        source=guard.PartnerLibrary(1), comments_enabled=True, project_id=uuid.UUID(int=1)
    )
    with pytest.raises(RequestRejectedError) as exc:
        await _comment(other)
    assert _refusal(exc) == (404, 'share_not_found')


# --- the routes, over a faked service ---------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.config import curation_accessors

    calls: list[Any] = []
    item = activity.ShareActivityItem(
        activity_id=uuid.UUID(int=10).hex, kind='comment', author={'name': 'Alice', 'kind': 'person'},
        body='hi', image_id=None, thumbnail_url=None, n_photos=None, sentence='Alice commented',
        created_at=NOW.isoformat(), can_delete=True,
    )  # fmt: skip
    state = SimpleNamespace(calls=calls, created=True)

    async def post_comment(scope: Any, **kw: Any) -> Any:
        calls.append(('comment', kw))
        return item

    async def post_like(scope: Any, **kw: Any) -> Any:
        calls.append(('like', kw))
        return item, state.created

    async def delete_activity(scope: Any, **kw: Any) -> None:
        calls.append(('delete', kw))

    async def activity_page(scope: Any, **kw: Any) -> Any:
        calls.append(('page', kw))
        if kw['after'] == 'garbage':
            raise CursorError('cursor is not one this route served')
        return activity.ShareActivity(
            items=[item],
            next_cursor=None,
            comments_enabled=True,
            comments_off_sentence=None,
            comment_max_length=MAX_COMMENT,
        )

    monkeypatch.setattr(activity, 'post_comment', post_comment)
    monkeypatch.setattr(activity, 'post_like', post_like)
    monkeypatch.setattr(activity, 'delete_activity', delete_activity)
    monkeypatch.setattr(activity, 'activity_page', activity_page)
    monkeypatch.setattr(
        curation_accessors, 'base_curation_config', lambda: SimpleNamespace(api_prefix='/curation')
    )
    monkeypatch.setattr(
        recipient, 'base_curation_config', lambda: SimpleNamespace(api_prefix='/curation')
    )
    app = FastAPI()
    app.include_router(recipient.router, prefix='/curation')
    app.dependency_overrides[album_scope] = lambda: _scope()
    app.dependency_overrides[current_principal] = lambda: Principal(
        kind='user', scopes=frozenset(), user_key=ME, user_id=uuid.UUID(int=ME)
    )
    test = TestClient(app)
    test.state = state  # type: ignore[attr-defined]
    return test


def test_a_comment_is_201_and_a_like_is_201_then_200_when_it_was_already_there(
    client: TestClient,
) -> None:
    url = f'{BASE}/activity'
    made = client.post(url, json={'body': 'What a day!', 'image_id': IMAGE})
    assert made.status_code == 201
    assert made.json()['kind'] == 'comment'
    liked = client.post(url, json={'image_id': IMAGE})
    assert liked.status_code == 201
    client.state.created = False  # type: ignore[attr-defined]
    assert client.post(url, json={'image_id': IMAGE}).status_code == 200
    kinds = [c[0] for c in client.state.calls]  # type: ignore[attr-defined]
    assert kinds == ['comment', 'like', 'like']
    sent = client.state.calls[0][1]  # type: ignore[attr-defined]
    assert (sent['person'], sent['body'], sent['image_id'], sent['share_id']) == (
        ME,
        'What a day!',
        IMAGE,
        SHARE_ID,
    )
    assert sent['base'] == BASE


@pytest.mark.parametrize(
    'body',
    [
        {},
        {'body': 'a' * (4 * MAX_COMMENT + 1)},
        {'body': 'x', 'extra': 1},
        {'image_id': 1},
    ],
)
def test_a_body_that_is_neither_a_comment_nor_a_like_is_refused_before_the_service(
    client: TestClient, body: dict[str, Any]
) -> None:
    assert client.post(f'{BASE}/activity', json=body).status_code == 422
    assert client.state.calls == []  # type: ignore[attr-defined]


def test_the_length_of_a_comment_is_the_services_to_judge_not_the_wire_models(
    client: TestClient,
) -> None:
    decomposed = 'e\u0301' * 1_000 + 'a'  # 2,001 code points, 1,001 after NFC
    assert client.post(f'{BASE}/activity', json={'body': decomposed}).status_code == 201
    assert client.post(f'{BASE}/activity', json={'body': ''}).status_code == 201
    assert [c[0] for c in client.state.calls] == ['comment', 'comment']  # type: ignore[attr-defined]
    assert (
        activity.clean_comment(decomposed) == 'e\u0301'.replace('e\u0301', '\u00e9') * 1_000 + 'a'
    )


def test_delete_is_204_and_the_list_passes_the_cursor_and_refuses_a_foreign_one(
    client: TestClient,
) -> None:
    assert client.delete(f'{BASE}/activity/{uuid.UUID(int=10).hex}').status_code == 204
    assert client.get(f'{BASE}/activity').json()['comment_max_length'] == MAX_COMMENT
    page = client.state.calls[-1][1]  # type: ignore[attr-defined]
    assert (page['person'], page['after'], page['limit']) == (ME, None, 50)
    bad = client.get(f'{BASE}/activity', params={'cursor': 'garbage'})
    assert (bad.status_code, bad.json()['detail']['error']) == (400, 'cursor_invalid')


def test_the_routes_are_in_the_access_and_role_tables() -> None:
    from src.domain.share_roles import ROUTE_ROLES
    from src.routers._access import route_class

    template = '/curation/shared/albums/{share_id}/activity'
    for method, path in (
        ('GET', template),
        ('POST', template),
        ('DELETE', f'{template}/{{activity_id}}'),
    ):
        assert route_class(method, path) == 'shared'
        assert ROUTE_ROLES[(method, path)] == 'viewer'


# --- the list: its statements, its merge and its cursor ------------------------------------------------------------

RULE = ['s.hidden = false', 's.trashed_at IS NULL']


def _sql(statement: Any) -> str:
    return str(statement.compile())


def test_the_list_reads_by_keyset_with_the_share_rule_as_one_exists_and_never_by_offset() -> None:
    for build in (repo.activity_stmt, repo.added_stmt):
        first, no_params = build(RULE, None)
        sql = _sql(first)
        assert no_params == {}
        assert 'OFFSET' not in sql.upper()
        assert 'ORDER BY k0 DESC, k1 DESC, k2 DESC' in sql
        assert 'AND s.hidden = false AND s.trashed_at IS NULL' in sql
        assert 'membership_state m' in sql  # the photo must still be in the album
    sql = _sql(repo.activity_stmt(RULE, None)[0])
    assert 'EXISTS (SELECT 1 FROM photo_state s' in sql
    assert 'a.photo_key IS NULL OR' in sql


def test_a_cursor_cuts_each_stream_by_the_same_row_comparison() -> None:
    after = [NOW, 1, 40]
    statement, params = repo.activity_stmt(RULE, after)
    assert '(a.created_at, 1::bigint, a.activity_key) <' in _sql(statement)
    assert params == {'ks0': NOW, 'ks1': 1, 'ks2': 40}
    statement, params = repo.added_stmt(RULE, after)
    assert '(g.at, 0::bigint, g.tie) <' in _sql(statement)
    assert params == params | {'ks1': 1}


def _comment_row(minute: int, key: int) -> repo.ActivityRow:
    at = NOW + dt.timedelta(minutes=minute)
    keys = {'k0': at, 'k1': 1, 'k2': key}
    return repo.ActivityRow(uuid.UUID(int=key), 'comment', ME, 'x', at, None, None, keys)


def _added_row(minute: int, tie: int) -> repo.AddedRow:
    at = NOW + dt.timedelta(minutes=minute)
    return repo.AddedRow(ME, None, 3, at, uuid.UUID(int=tie), KEY, {'k0': at, 'k1': 0, 'k2': tie})


def test_the_two_streams_are_merged_newest_first_and_the_cursor_resumes_after_the_last_line() -> (
    None
):
    comments = [_comment_row(5, 9), _comment_row(1, 8)]
    added = [_added_row(5, 3), _added_row(2, 2)]
    kept, cursor = activity._merged(comments, added, 3)
    assert [type(r).__name__ for r in kept] == ['ActivityRow', 'AddedRow', 'AddedRow']
    assert [r.keys['k0'].minute for r in kept] == [
        5,
        5,
        2,
    ]  # at equal time a comment comes before photos added
    assert cursor is not None
    state = decode_cursor_state(cursor, repo.ACTIVITY_SORT).after
    assert state == [kept[-1].keys['k0'], 0, 2]
    # the rest after that cursor is the last comment: comparisons agree with the sort
    assert (comments[1].keys['k0'], 1, 8) < (state[0], state[1], state[2])
    last, no_cursor = activity._merged(comments, added, 4)
    assert len(last) == 4
    assert no_cursor is None


# --- the database tier (pending the wave run) -------------------------------------------------------------------


def _db_imports() -> Any:
    from _people import named
    from _sharing_rows import grant

    return named, grant


@asynccontextmanager
async def _as(s: Any, user: int) -> Any:
    async with guard.album_binding(str(s.share_id), user_key=user, method='POST') as scope:
        yield scope


async def _say(
    s: Any, user: int, body: str, image: str | None = None, public: uuid.UUID | None = None
) -> Any:
    async with _as(s, user) as scope:
        return await activity.post_comment(
            scope, person=user, person_id=public or uuid.uuid4(), share_id=str(s.share_id), body=body,
            image_id=image, base=BASE,
        )  # fmt: skip


async def _page(s: Any, user: int, limit: int = 50, after: str | None = None) -> Any:
    async with _as(s, user) as scope:
        return await activity.activity_page(scope, person=user, after=after, limit=limit, base=BASE)


@pytest.fixture
def folks(
    shared: Any, super_conn: Any, monkeypatch: pytest.MonkeyPatch
) -> Iterator[SimpleNamespace]:
    """The owner, Alice (contributor), Bob (viewer) and Carol (no share); email on."""
    from src.config.accounts import account_settings
    from src.config.smtp import smtp_settings

    named, grant = _db_imports()
    monkeypatch.setenv('OP_SMTP_HOST', 'mail.example.test')
    monkeypatch.setenv('OP_SMTP_FROM', 'photos@example.test')
    monkeypatch.setenv('OP_PUBLIC_URL', 'https://photos.example.test')
    smtp_settings.cache_clear()
    account_settings.cache_clear()
    bob = named(super_conn, 'Bob')
    grant(super_conn, shared.lib, user=bob[0], role='viewer')
    carol = named(super_conn, 'Carol')
    alice_id = super_conn.execute(
        'SELECT id FROM users WHERE user_key = %s', (shared.alice,)
    ).fetchone()[0]
    yield SimpleNamespace(
        owner=shared.lib.owner, alice=shared.alice, alice_id=alice_id, bob=bob, carol=carol
    )
    smtp_settings.cache_clear()
    account_settings.cache_clear()


def _rows(conn: Any, share: int, kind: str | None = None) -> list[Any]:
    return conn.execute(
        'SELECT body, kind, author_user_key, photo_key FROM share_activity WHERE share_key = %s '
        'AND (%s::text IS NULL OR kind = %s) ORDER BY activity_key',
        (share, kind, kind),
    ).fetchall()


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_30_crafted_inputs_are_stored_byte_for_byte_and_served_as_plain_strings(
    shared: Any, folks: SimpleNamespace
) -> None:
    sent = [t for t in CRAFTED if len(t) <= MAX_COMMENT and not BIDI_CONTROLS & set(t)]
    for text in sent:
        item = await _say(shared, folks.bob[0], text)
        assert item.body == text
    stored = [r[0] for r in _rows(shared.conn, shared.lib.share, 'comment')]
    assert stored == sent
    page = await _page(shared, folks.bob[0], limit=len(sent))
    assert sorted(i.body for i in page.items) == sorted(sent)
    for refused in (t for t in CRAFTED if len(t) <= MAX_COMMENT and BIDI_CONTROLS & set(t)):
        with pytest.raises(RequestRejectedError):
            await _say(shared, folks.bob[0], refused)
    assert len(_rows(shared.conn, shared.lib.share, 'comment')) == len(sent)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_viewer_comments_and_likes_and_a_person_with_no_share_gets_the_one_404(
    shared: Any, folks: SimpleNamespace
) -> None:
    photo = shared.ids([0])[0]
    item = await _say(shared, folks.bob[0], 'Lovely', photo)
    assert item.sentence == 'Bob commented'
    async with _as(shared, folks.bob[0]) as scope:
        first, created = await activity.post_like(
            scope, person=folks.bob[0], image_id=photo, base=BASE
        )
        again, created_again = await activity.post_like(
            scope, person=folks.bob[0], image_id=photo, base=BASE
        )
    assert (created, created_again, again.activity_id) == (True, False, first.activity_id)
    assert len(_rows(shared.conn, shared.lib.share, 'like')) == 1
    with pytest.raises(RequestRejectedError) as exc:
        await _say(shared, folks.carol[0], 'Let me in')
    assert _refusal(exc) == (404, 'share_not_found')


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_author_deletes_their_own_another_member_cannot_and_the_owner_can(
    shared: Any, folks: SimpleNamespace
) -> None:
    mine = await _say(shared, folks.bob[0], 'mine')
    theirs = await _say(shared, shared.alice, 'hers')
    async with _as(shared, folks.bob[0]) as scope:
        with pytest.raises(RequestRejectedError) as exc:
            await activity.delete_activity(
                scope, person=folks.bob[0], activity_id=theirs.activity_id
            )
        assert _refusal(exc) == (404, 'share_not_found')
        await activity.delete_activity(scope, person=folks.bob[0], activity_id=mine.activity_id)
    # the library's owner holds no grant, so the guard does not take them in: the rule is the service's
    async with _as(shared, shared.alice) as scope:
        await activity.delete_activity(scope, person=folks.owner, activity_id=theirs.activity_id)
    assert _rows(shared.conn, shared.lib.share) == []


@pytest.mark.db
@pytest.mark.asyncio
async def test_comments_off_refuses_new_ones_and_keeps_the_old_visible(
    shared: Any, folks: SimpleNamespace
) -> None:
    await _say(shared, folks.bob[0], 'before')
    shared.sql(
        'UPDATE album_shares SET comments_enabled = false WHERE share_key = %s', shared.lib.share
    )
    with pytest.raises(RequestRejectedError) as exc:
        await _say(shared, folks.bob[0], 'after')
    assert _refusal(exc) == (403, 'share_comment_refused')
    page = await _page(shared, folks.bob[0])
    assert [i.body for i in page.items] == ['before']
    assert (page.comments_enabled, page.comments_off_sentence) == (False, COMMENTS_OFF_WORDS)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_comment_on_a_photo_that_stopped_being_shared_is_the_one_404(
    shared: Any, folks: SimpleNamespace
) -> None:
    hidden, trashed = shared.ids([0])[0], shared.ids([1])[0]
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', shared.key(0))
    shared.sql('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', shared.key(1))
    for image in (hidden, trashed, shared.ids([7])[0]):  # the last is not in the album
        with pytest.raises(RequestRejectedError) as exc:
            await _say(shared, folks.bob[0], 'too late', image)
        assert _refusal(exc) == (404, 'share_not_found')
    assert _rows(shared.conn, shared.lib.share) == []


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_photo_that_is_hidden_leaves_the_list_and_comes_back_with_its_comments(
    shared: Any, folks: SimpleNamespace
) -> None:
    kept, hidden = shared.ids([0])[0], shared.ids([1])[0]
    await _say(shared, folks.bob[0], 'on the kept one', kept)
    await _say(shared, folks.bob[0], 'on the hidden one', hidden)
    await _say(shared, folks.bob[0], 'on the album')
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', shared.key(1))
    assert sorted(i.body for i in (await _page(shared, folks.bob[0])).items) == [
        'on the album',
        'on the kept one',
    ]
    shared.sql('UPDATE photo_state SET hidden = false WHERE photo_key = %s', shared.key(1))
    assert len((await _page(shared, folks.bob[0])).items) == 3
    shared.sql('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', shared.key(1))
    with pytest.raises(RequestRejectedError):
        await _say(shared, folks.bob[0], 'too late', hidden)


@pytest.mark.db
@pytest.mark.asyncio
async def test_an_erased_photo_takes_its_comments_and_likes_with_it(
    shared: Any, folks: SimpleNamespace
) -> None:
    photo = shared.ids([2])[0]
    await _say(shared, folks.bob[0], 'gone soon', photo)
    async with _as(shared, folks.bob[0]) as scope:
        await activity.post_like(scope, person=folks.bob[0], image_id=photo, base=BASE)
    shared.conn.execute('DELETE FROM photos WHERE photo_key = %s', (shared.key(2),))
    assert _rows(shared.conn, shared.lib.share) == []
    assert (await _page(shared, folks.bob[0])).items == []


@pytest.mark.db
@pytest.mark.asyncio
async def test_one_comment_writes_one_comment_added_row_for_the_owner_and_none_for_their_own(
    shared: Any, folks: SimpleNamespace
) -> None:
    await _say(shared, folks.bob[0], 'one', public=folks.bob[1])
    await _say(shared, folks.bob[0], 'two', public=folks.bob[1])
    rows = shared.conn.execute(
        "SELECT user_key, payload, dedupe_key FROM notification_outbox WHERE kind = 'comment_added' "
        "AND payload->>'share_id' = %s",
        (str(shared.share_id),),
    ).fetchall()
    assert [r[0] for r in rows] == [folks.owner, folks.owner]
    assert len({r[2] for r in rows}) == 2
    assert all(set(r[1]) == {'share_id', 'author'} for r in rows)


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_list_holds_comments_likes_and_photos_added_by_author_and_day_across_pages(
    shared: Any, folks: SimpleNamespace
) -> None:
    for i in (3, 4, 5):
        shared.sql(
            'INSERT INTO share_contributions (share_key, photo_key, project_id, contributor_user_key, created_at) '
            "VALUES (%s, %s, %s, %s, '2026-12-01 10:00:00+00')",
            shared.lib.share, shared.key(i), shared.lib.project, shared.alice,
        )  # fmt: skip
    shared.sql(
        'INSERT INTO share_contributions (share_key, photo_key, project_id, contributor_user_key, created_at) '
        "VALUES (%s, %s, %s, %s, '2026-12-02 10:00:00+00')",
        shared.lib.share, shared.key(0), shared.lib.project, shared.alice,
    )  # fmt: skip
    await _say(shared, folks.bob[0], 'a comment', shared.ids([3])[0])
    async with _as(shared, folks.bob[0]) as scope:
        await activity.post_like(scope, person=folks.bob[0], image_id=shared.ids([4])[0], base=BASE)
    shared.sql('UPDATE photo_state SET hidden = true WHERE photo_key = %s', shared.key(5))
    seen: list[Any] = []
    after = None
    while True:
        page = await _page(shared, folks.bob[0], limit=2, after=after)
        seen.extend(page.items)
        if page.next_cursor is None:
            break
        after = page.next_cursor
    assert [i.kind for i in seen].count('photos_added') == 2
    counts = sorted(i.n_photos for i in seen if i.kind == 'photos_added')
    assert counts == [1, 2]  # one on the 2nd, two on the 1st (the hidden one is not counted)
    assert sorted(i.sentence for i in seen if i.kind == 'photos_added') == [
        'Alice added 2 photos',
        'Alice added a photo',
    ]
    assert len(seen) == 4
    assert len({(i.kind, i.activity_id, i.created_at) for i in seen}) == 4
    mine = [i for i in seen if i.kind in ('comment', 'like')]
    assert all(i.can_delete for i in mine)
    assert not any(i.can_delete for i in seen if i.kind == 'photos_added')
