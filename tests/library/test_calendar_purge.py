"""Disconnecting a Google account: the grant is revoked, the secret is deleted completely, and a purge
deletes the calendars, entries and matches and says how many. ``dry_run`` counts and changes nothing.

Google is the recorded fake of ``_calendar_fakes``; the rows are a dict (the cascade itself is the
database test at the end, pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid

import pytest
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
from cryptography.fernet import Fernet

from src.core.exceptions import RequestRejectedError
from src.services.library.calendar import accounts, secrets as calendar_secrets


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
