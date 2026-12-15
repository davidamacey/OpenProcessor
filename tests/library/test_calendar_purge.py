"""Disconnecting a Google account: the grant is revoked, the secret is deleted completely, and a purge
deletes the calendars, entries and matches and says how many. ``dry_run`` counts and changes nothing.

Google is the recorded fake of ``_calendar_fakes``; the rows are a dict (the cascade itself is the
database test at the end, pending the wave run).
"""

from __future__ import annotations

import ast
import asyncio
import datetime as dt
import uuid
from pathlib import Path
from typing import Any

import pytest
from _calendar_album_world import (
    JUNE_FIRST,
    entry,
    image_ids,
    make,
    photos_of,
    run,
    serve,
    source,
    suggest,
)
from _calendar_fakes import (
    CANARIES,
    NO_SESSION,
    PROJECT,
    REFRESH_TOKEN,
    REVOKE_URL,
    FakeRepo,
    FakeTx,
    GoogleWorld,
    install_grants,
    secrets_folder,
)
from _exclusion_worlds import _sql, create_person_rule
from _scan import parsed, spelling
from cryptography.fernet import Fernet

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_calendar
from src.schemas.curation.library_today import SmartAlbumPhotosRequest
from src.services.library.calendar import accounts, albums, secrets as calendar_secrets


class Setup:
    def __init__(self, google: GoogleWorld, repo: FakeRepo, tx: FakeTx, key: bytes) -> None:
        self.google, self.repo, self.tx, self.key = google, repo, tx, key
        self.tx_open_at_google: list[bool] = []
        google.on_call = lambda _c: self.tx_open_at_google.append(tx.open)
        self.account = repo.put_account()
        sealed = calendar_secrets.seal(REFRESH_TOKEN)
        repo.secrets[self.account.account_key] = (sealed.ciphertext, sealed.key_id)
        repo.scopes[self.account.account_key] = ['calendar.events.readonly']
        repo.sources[self.account.account_key] = {'anna@example.org': object()}
        repo.events[self.account.account_key] = 5
        repo.matches[self.account.account_key] = 2

    @property
    def wire_id(self) -> str:
        return str(self.account.account_id)

    def disconnect(
        self, account_id: str | None = None, *, purge: bool = False, dry_run: bool = False
    ):
        return asyncio.run(
            accounts.disconnect(
                NO_SESSION, PROJECT, account_id or self.wire_id, purge=purge, dry_run=dry_run
            )
        )

    def listed(self) -> list[str]:
        return [
            a.account_id for a in asyncio.run(accounts.list_accounts(NO_SESSION, PROJECT)).accounts
        ]


@pytest.fixture
def setup(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Setup:
    key = secrets_folder(tmp_path, monkeypatch)
    repo, tx = FakeRepo(), FakeTx()
    monkeypatch.setattr(accounts, 'repo', repo)
    monkeypatch.setattr(accounts, 'project_tx', tx)
    install_grants(monkeypatch, repo)
    return Setup(GoogleWorld().install(monkeypatch), repo, tx, key)


def test_a_disconnect_without_purge_revokes_and_deletes_only_the_secret(setup: Setup) -> None:
    done = setup.disconnect()
    key = setup.account.account_key
    assert (done.revoked, done.n_events_deleted, done.n_matches_deleted) == (True, 0, 0)
    assert setup.google.revoked == [REFRESH_TOKEN]
    assert setup.repo.secrets[key] == (None, None)
    assert setup.repo.scopes[key] == []
    assert setup.repo.rows[key].status == 'disabled'
    assert setup.repo.events[key] == 5  # the frozen snapshot stays
    assert setup.repo.matches[key] == 2
    assert key in setup.repo.sources


def _twin(setup: Setup):
    """Another account of the same Google person (in another library), holding its own grant."""
    twin = setup.repo.put_account(subject=setup.account.provider_subject)
    setup.repo.put_grant(twin)
    return twin


def test_a_disconnect_does_not_revoke_while_another_account_holds_the_same_person(
    setup: Setup,
) -> None:
    twin = _twin(setup)
    done = setup.disconnect()
    assert done.revoked is False  # Google's revoke would have ended the other account's grant too
    assert setup.google.revoked == []
    assert setup.repo.secrets[setup.account.account_key] == (None, None)  # the local secret is gone
    assert setup.repo.secrets[twin.account_key][0] is not None
    # the last holder's disconnect does revoke
    last = setup.disconnect(str(twin.account_id))
    assert last.revoked is True
    assert setup.google.revoked == [REFRESH_TOKEN]


def test_a_purge_does_not_revoke_while_another_account_holds_the_same_person(setup: Setup) -> None:
    twin = _twin(setup)
    done = setup.disconnect(purge=True)
    assert (done.revoked, done.n_events_deleted) == (False, 5)
    assert setup.google.revoked == []
    assert setup.account.account_key not in setup.repo.rows
    assert setup.repo.secrets[twin.account_key][0] is not None


def test_a_purge_counts_first_then_deletes_everything_of_the_account(setup: Setup) -> None:
    key = setup.account.account_key
    done = setup.disconnect(purge=True)
    assert (done.revoked, done.n_events_deleted, done.n_matches_deleted) == (True, 5, 2)
    assert setup.google.revoked == [REFRESH_TOKEN]
    assert setup.listed() == []
    after = asyncio.run(setup.repo.counts_of(NO_SESSION, PROJECT, key))
    assert (after.events, after.matches) == (0, 0)
    assert key not in setup.repo.sources
    assert key not in setup.repo.secrets


def test_a_second_purge_finds_nothing(setup: Setup) -> None:
    setup.disconnect(purge=True)
    with pytest.raises(RequestRejectedError) as caught:
        setup.disconnect(purge=True)
    assert caught.value.status_code == 404


def test_the_dry_run_counts_what_a_purge_would_delete_and_changes_nothing(setup: Setup) -> None:
    key = setup.account.account_key
    before = dict(setup.repo.secrets), dict(setup.repo.rows)
    done = setup.disconnect(purge=True, dry_run=True)
    assert (done.revoked, done.n_events_deleted, done.n_matches_deleted) == (False, 5, 2)
    assert setup.google.calls == []  # nobody is called
    assert (dict(setup.repo.secrets), dict(setup.repo.rows)) == before
    assert setup.repo.events[key] == 5


def test_the_dry_run_of_a_disconnect_that_keeps_the_events_counts_zero(setup: Setup) -> None:
    done = setup.disconnect(purge=False, dry_run=True)
    assert (done.n_events_deleted, done.n_matches_deleted) == (0, 0)
    assert setup.google.calls == []


def test_the_token_goes_in_the_revoke_body_never_in_the_address(setup: Setup) -> None:
    setup.disconnect()
    (call,) = [c for c in setup.google.calls if c.url == REVOKE_URL]
    assert call.method.upper() == 'POST'
    assert call.form == {'token': REFRESH_TOKEN}
    assert call.params == {}
    assert call.timeout is not None
    assert all(secret not in call.url for secret in CANARIES)


def test_no_database_transaction_is_open_while_google_is_called(setup: Setup) -> None:
    setup.disconnect(purge=True)
    assert setup.tx_open_at_google == [False]
    assert setup.tx.opened == 3  # the read, the claim, then the delete


def test_the_account_is_claimed_before_google_is_asked_to_revoke(setup: Setup) -> None:
    """A sync running now stops writing before the revoke can make it see a lost grant."""
    key = setup.account.account_key
    seen: list[str] = []
    setup.google.on_call = lambda call: seen.append(setup.repo.rows[key].status)
    setup.disconnect()
    assert seen == ['disabled']


def test_when_google_cannot_be_reached_the_disconnect_goes_ahead_and_says_it_was_not_revoked(
    setup: Setup,
) -> None:
    setup.google.unreachable = True
    done = setup.disconnect(purge=True)
    assert (done.revoked, done.n_events_deleted) == (False, 5)
    assert setup.listed() == []


def test_when_google_refuses_the_revoke_it_is_reported_not_revoked(setup: Setup) -> None:
    setup.google.revoke_status = 500
    assert setup.disconnect().revoked is False


def test_a_token_that_is_already_invalid_counts_as_revoked(setup: Setup) -> None:
    setup.google.revoke_status = 400
    setup.google.revoke_body = {
        'error': 'invalid_token'
    }  # what Google answers for a token it dropped
    assert setup.disconnect().revoked is True


def test_a_secret_no_key_opens_is_deleted_without_a_revoke(tmp_path, setup: Setup) -> None:
    (tmp_path / 'token_key').write_bytes(
        Fernet.generate_key() + b'\n'
    )  # a restore with another key
    done = setup.disconnect(purge=True)
    assert done.revoked is False
    assert setup.google.calls == []
    assert setup.listed() == []


def test_an_unknown_account_is_a_404_and_touches_nothing(setup: Setup) -> None:
    for wanted in (str(uuid.uuid4()), 'not-a-uuid'):
        with pytest.raises(RequestRejectedError) as caught:
            setup.disconnect(wanted, purge=True)
        assert caught.value.status_code == 404
    assert setup.google.calls == []
    assert setup.listed() == [setup.wire_id]


# --- an album outlives its entry (pending the wave run: needs the test database) -------------------------


def _two_days(world: dict[str, Any], source_key: int, name: str = 'Weekend') -> tuple[int, str]:
    return entry(world, source_key, name, JUNE_FIRST, JUNE_FIRST + dt.timedelta(days=1, hours=8))


def _external_id(world: dict[str, Any], key: int) -> str:
    return _sql(
        world['pg'], 'SELECT external_id FROM calendar_events WHERE calendar_event_key = %s', key
    )[0][0]


def _album(world: dict[str, Any], album_id: str) -> tuple[Any, ...]:
    return _sql(
        world['pg'],
        'SELECT kind, state, calendar_event_key, rule FROM smart_albums WHERE smart_album_id = %s',
        album_id,
    )[0]


def _delete(world: dict[str, Any], fn: Any) -> int:
    return asyncio.run(run(world, fn))


@pytest.mark.db
def test_a_saved_album_keeps_its_photos_when_its_entry_is_deleted(world: dict[str, Any]) -> None:
    src = source(world)
    key, entry_id = _two_days(world, src)
    album = asyncio.run(make(world, entry_id))
    body = SmartAlbumPhotosRequest(image_ids=image_ids(world, 5))
    asyncio.run(
        serve(world, lambda s: albums.add_photos(s, world['project'], album.smart_album_id, body))
    )
    gone = SmartAlbumPhotosRequest(image_ids=image_ids(world, 0))
    asyncio.run(
        serve(
            world, lambda s: albums.remove_photos(s, world['project'], album.smart_album_id, gone)
        )
    )
    before = asyncio.run(photos_of(world, album.smart_album_id))
    assert before == {world['keys'][i] for i in (1, 5)}
    external = _external_id(world, key)
    assert (
        _delete(
            world, lambda s: library_calendar.delete_events(s, world['project'], src, [external])
        )
        == 1
    )
    kind, state, event_key, rule = _album(world, album.smart_album_id)
    assert (kind, state, event_key) == ('calendar_album', 'saved', None)
    assert rule['rules'][0]['field'] == 'taken_at'
    assert asyncio.run(photos_of(world, album.smart_album_id)) == before


@pytest.mark.db
def test_a_frozen_album_still_leaves_out_the_blocked_person_and_a_utility_photo(
    world: dict[str, Any],
) -> None:
    src = source(world)
    key, entry_id = entry(
        world, src, 'Four days', JUNE_FIRST, JUNE_FIRST + dt.timedelta(days=3, hours=8)
    )
    album = asyncio.run(make(world, entry_id))
    asyncio.run(create_person_rule(world, 'block'))
    before = asyncio.run(photos_of(world, album.smart_album_id))
    assert world['keys'][0] not in before
    assert world['keys'][3] in before
    _delete(world, lambda s: library_calendar.delete_events_not_in(s, world['project'], src, []))
    assert _album(world, album.smart_album_id)[2] is None
    assert asyncio.run(photos_of(world, album.smart_album_id)) == before
    _sql(
        world['pg'],
        'UPDATE photo_state SET utility_by_metadata = true WHERE photo_key = %s',
        world['keys'][1],
    )
    assert world['keys'][1] not in asyncio.run(photos_of(world, album.smart_album_id))
    assert key


@pytest.mark.db
def test_a_suggested_or_dismissed_album_is_deleted_with_its_entry(world: dict[str, Any]) -> None:
    src = source(world)
    suggested, _ = entry(world, src, 'One')
    dismissed, _ = entry(world, src, 'Two')
    saved_id = entry(world, src, 'Three')[1]
    asyncio.run(suggest(world, [suggested, dismissed]))
    (mine,) = _sql(
        world['pg'],
        'SELECT smart_album_id FROM smart_albums WHERE calendar_event_key = %s',
        dismissed,
    )
    asyncio.run(serve(world, lambda s: albums.dismiss(s, world['project'], str(mine[0]))))
    asyncio.run(make(world, saved_id))
    _delete(world, lambda s: library_calendar.delete_events_not_in(s, world['project'], src, []))
    left = _sql(
        world['pg'], 'SELECT state FROM smart_albums WHERE project_id = %s', world['project']
    )
    assert left == [('saved',)]


@pytest.mark.db
def test_the_occurrences_of_a_recurring_entry_freeze_their_albums_too(
    world: dict[str, Any],
) -> None:
    src = source(world)
    key, entry_id = _two_days(world, src)
    _sql(
        world['pg'],
        "UPDATE calendar_events SET recurring_event_id = 'master' WHERE calendar_event_key = %s",
        key,
    )
    album = asyncio.run(make(world, entry_id))
    before = asyncio.run(photos_of(world, album.smart_album_id))
    assert (
        _delete(
            world,
            lambda s: library_calendar.delete_instances_not_in(
                s, world['project'], src, 'master', []
            ),
        )
        == 1
    )
    assert _album(world, album.smart_album_id)[:3] == ('calendar_album', 'saved', None)
    assert asyncio.run(photos_of(world, album.smart_album_id)) == before


@pytest.mark.db
def test_a_purge_of_the_account_freezes_the_albums_of_its_entries(world: dict[str, Any]) -> None:
    src = source(world)
    _, entry_id = _two_days(world, src)
    album = asyncio.run(make(world, entry_id))
    before = asyncio.run(photos_of(world, album.smart_album_id))
    (account,) = _sql(
        world['pg'], 'SELECT account_key FROM calendar_sources WHERE source_key = %s', src
    )[0]
    _delete(world, lambda s: library_calendar.delete_account(s, world['project'], account))
    assert (
        _sql(
            world['pg'],
            'SELECT count(*) FROM calendar_events WHERE project_id = %s',
            world['project'],
        )[0][0]
        == 0
    )
    assert _album(world, album.smart_album_id)[:3] == ('calendar_album', 'saved', None)
    assert asyncio.run(photos_of(world, album.smart_album_id)) == before


def test_entries_are_deleted_only_by_the_helpers_that_freeze_albums_first() -> None:
    """No caller can forget the freeze: the one module that deletes entries does it behind one function, and
    every other module reaches deletion through that module's helpers."""
    root = Path(__file__).resolve().parents[2] / 'src'
    deleting = sorted(
        str(p.relative_to(root))
        for p in {
            *spelling('delete(CalendarEvent', root),
            *spelling('DELETE FROM calendar_events', root),
        }
    )
    assert deleting == ['db/repos/library_calendar.py']
    tree = parsed(root / 'db/repos/library_calendar.py')
    freezing = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef)
        and any(isinstance(n, ast.Name) and n.id == 'freeze_albums_of' for n in ast.walk(node))
    }
    assert {'_delete_entries', 'delete_account'} <= freezing
    for name in ('delete_events', 'delete_events_not_in', 'delete_instances_not_in'):
        node = next(
            n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == name
        )
        assert any(isinstance(n, ast.Name) and n.id == '_delete_entries' for n in ast.walk(node)), (
            name
        )
