"""Passwords: the policy, the rehash, the bound on hashing and the same cost for every failure."""

from __future__ import annotations

import threading
import time
from dataclasses import fields
from typing import TYPE_CHECKING, Any

import anyio
import pytest
from argon2 import PasswordHasher, extract_parameters

from src.config.accounts import account_settings
from src.services.accounts import AccountRefusalError, hash_limiter, passwords


if TYPE_CHECKING:
    from pathlib import Path


LISTED = 'correct horse battery staple'
GOOD = 'a long phrase about cats'


@pytest.fixture(autouse=True)
def _fresh_limiter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """One limiter per test (an anyio limiter belongs to the loop that first used it) and a small list
    in a temporary file: the real list is the owner's to add."""
    hash_limiter._Slots.limiter = None
    listed = tmp_path / 'common_passwords.txt'
    listed.write_text(LISTED + '\n', encoding='utf-8')
    monkeypatch.setattr(passwords, 'COMMON_PASSWORDS_FILE', listed)
    passwords._read_common_passwords.cache_clear()


def test_a_password_of_seven_characters_is_refused_under_the_default() -> None:
    with pytest.raises(AccountRefusalError) as caught:
        passwords.check_policy('x' * 7)
    assert (caught.value.status, caught.value.code) == (422, 'password_too_short')


def test_a_password_of_eight_characters_is_accepted_under_the_default() -> None:
    assert passwords.check_policy('y' * 8) == 'y' * 8


def test_the_shortest_password_is_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_PASSWORD_MIN_LENGTH', '15')
    account_settings.cache_clear()
    with pytest.raises(AccountRefusalError) as caught:
        passwords.check_policy('x' * 14)
    assert caught.value.code == 'password_too_short'
    assert passwords.check_policy('y' * 15) == 'y' * 15


def test_a_password_over_the_longest_is_refused() -> None:
    with pytest.raises(AccountRefusalError) as caught:
        passwords.check_policy('z' * 257)
    assert caught.value.code == 'password_too_long'


def test_a_listed_password_is_refused_whatever_its_case() -> None:
    for candidate in (LISTED, LISTED.upper(), LISTED.title()):
        with pytest.raises(AccountRefusalError) as caught:
            passwords.check_policy(candidate)
        assert caught.value.code == 'password_common'


def test_length_counts_characters_after_normalisation() -> None:
    wide = 'ａ' * 15  # fullwidth letters: 15 characters, one NFKC form each
    assert passwords.check_policy(wide) == 'a' * 15
    assert passwords.check_policy('ﬁ' * 8) == 'fi' * 8  # one ligature normalises to two letters


@pytest.mark.asyncio
async def test_a_hash_verifies_and_a_wrong_password_does_not() -> None:
    stored = await passwords.hash_password(GOOD)
    assert stored.startswith('$argon2id$v=19$m=65536,t=3,p=4$')
    assert await passwords.verify_password(stored, GOOD) == (True, None)
    assert await passwords.verify_password(stored, GOOD + '!') == (False, None)


@pytest.mark.asyncio
async def test_the_hasher_is_a_setting_and_the_product_default_is_rfc_9106(world: object) -> None:
    from src.config.accounts import AccountSettings

    factory = next(
        f for f in fields(AccountSettings) if f.name == 'password_hasher'
    ).default_factory
    assert callable(factory)
    default = factory()
    assert default.hash(GOOD).startswith('$argon2id$v=19$m=65536,t=3,p=4$')
    # the ``world`` fixture builds settings with argon2-cffi's cheapest profile, so a hash is cheap
    assert (await passwords.hash_password(GOOD)).startswith('$argon2id$v=19$m=8,t=1,p=1$')


@pytest.mark.asyncio
async def test_a_hash_made_with_old_parameters_is_rehashed_after_a_good_sign_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weak = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1)
    old = weak.hash(GOOD)
    ok, new_hash = await passwords.verify_password(old, GOOD)
    assert ok is True
    assert new_hash is not None
    assert new_hash.startswith('$argon2id$v=19$m=65536,t=3,p=4$')
    assert passwords._hasher().verify(new_hash, GOOD)


@pytest.mark.asyncio
async def test_no_rehash_after_a_failed_sign_in() -> None:
    weak = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1)
    assert await passwords.verify_password(weak.hash(GOOD), 'not the one') == (False, None)


@pytest.mark.asyncio
async def test_a_stored_value_that_does_not_parse_is_a_failure_not_an_error() -> None:
    assert await passwords.verify_password('not a hash', GOOD) == (False, None)


@pytest.mark.asyncio
async def test_with_nothing_to_verify_the_dummy_hash_is_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []
    real = passwords._hasher()

    class Spy:
        def verify(self, hashed: str, password: str) -> bool:
            seen.append(hashed)
            return real.verify(hashed, password)

        def hash(self, password: str) -> str:
            return real.hash(password)

    monkeypatch.setattr(passwords, '_hasher', lambda: Spy())
    passwords._dummy_hash_for.cache_clear()
    for stored in (None, ''):
        assert await passwords.verify_password(stored, GOOD) == (False, None)
    assert len(seen) == 2
    assert all(h.startswith('$argon2id$') for h in seen)


@pytest.mark.asyncio
async def test_the_dummy_password_does_not_sign_anyone_in() -> None:
    assert await passwords.verify_password(None, passwords._DUMMY_PASSWORD) == (False, None)


@pytest.mark.asyncio
async def test_every_failure_verifies_one_hash_made_with_the_same_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cost of a failed sign-in is the cost of one Argon2id verification at the parameters the stored
    hashes carry, whichever way it fails (an unknown email, an account with no password, a wrong password).
    The work is counted, not timed: a wall-clock bound fails on a loaded host and passes on a quiet one for
    the wrong reasons; the measured timing is the chapter 13 timing row's."""
    stored = await passwords.hash_password(GOOD)
    real = passwords._hasher()
    verified: list[str] = []

    class Spy:
        def verify(self, hashed: str, password: str) -> bool:
            verified.append(hashed)
            return real.verify(hashed, password)

        def hash(self, password: str) -> str:
            return real.hash(password)

    monkeypatch.setattr(passwords, '_hasher', lambda: Spy())
    passwords._dummy_hash_for.cache_clear()
    costs = []
    for hash_, password in ((None, GOOD), ('', GOOD), (stored, 'a wrong long phrase here')):
        verified.clear()
        assert await passwords.verify_password(hash_, password) == (False, None)
        assert len(verified) == 1, f'{hash_!r}: {len(verified)} verifications'
        costs.append(extract_parameters(verified[0]))
    assert costs[0] == costs[1] == costs[2] == extract_parameters(stored)


class _Gauge:
    """A fake slow hasher: counts the calls in flight at once."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.now = 0
        self.peak = 0
        self.calls = 0
        self._lock = threading.Lock()

    def __call__(self, *_args: Any) -> int:
        with self._lock:
            self.now += 1
            self.calls += 1
            self.peak = max(self.peak, self.now)
        time.sleep(self.seconds)
        with self._lock:
            self.now -= 1
        return 1


@pytest.mark.asyncio
async def test_ten_concurrent_hashes_run_two_at_a_time() -> None:
    gauge = _Gauge(0.05)
    async with anyio.create_task_group() as group:
        for _ in range(10):
            group.start_soon(hash_limiter.run_hashing, gauge)
    assert gauge.calls == 10
    assert gauge.peak == 2


@pytest.mark.asyncio
async def test_a_call_that_waits_too_long_is_refused_and_nothing_is_hashed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hash_limiter, 'HASH_WAIT_SECONDS', 0.05)
    slow = _Gauge(0.5)
    fast = _Gauge(0)
    refusals: list[AccountRefusalError] = []

    async def third() -> None:
        try:
            await hash_limiter.run_hashing(fast)
        except AccountRefusalError as exc:
            refusals.append(exc)

    async with anyio.create_task_group() as group:
        group.start_soon(hash_limiter.run_hashing, slow)
        group.start_soon(hash_limiter.run_hashing, slow)
        await anyio.sleep(0.05)  # both slots are taken
        group.start_soon(third)
    assert fast.calls == 0
    assert [(r.status, r.code, r.retry_after) for r in refusals] == [(503, 'sign_in_busy', 2)]


@pytest.mark.asyncio
async def test_a_slot_is_given_back_when_the_hash_fails() -> None:
    def boom(*_args: object) -> None:
        raise RuntimeError('hashing failed')

    for _ in range(5):
        with pytest.raises(RuntimeError):
            await hash_limiter.run_hashing(boom)
    assert hash_limiter.hash_limiter().borrowed_tokens == 0


def test_with_no_list_there_is_no_blocklist_and_no_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(passwords, 'COMMON_PASSWORDS_FILE', tmp_path / 'absent.txt')
    passwords._read_common_passwords.cache_clear()
    assert passwords.check_policy(GOOD) == GOOD
    assert passwords.check_policy(LISTED) == LISTED


def test_the_start_says_so_when_there_is_no_list_and_is_silent_when_there_is_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(passwords, 'COMMON_PASSWORDS_FILE', tmp_path / 'absent.txt')
    with caplog.at_level('WARNING', logger=passwords.logger.name):
        passwords.log_blocklist_state()
    assert [r.getMessage() for r in caplog.records] == [
        'no common-password list; set one for a public install'
    ]
    caplog.clear()
    present = tmp_path / 'present.txt'
    present.write_text(LISTED + '\n', encoding='utf-8')
    monkeypatch.setattr(passwords, 'COMMON_PASSWORDS_FILE', present)
    with caplog.at_level('WARNING', logger=passwords.logger.name):
        passwords.log_blocklist_state()
    assert caplog.records == []


def test_a_list_put_in_place_later_is_read_on_the_next_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    late = tmp_path / 'late.txt'
    monkeypatch.setattr(passwords, 'COMMON_PASSWORDS_FILE', late)
    passwords._read_common_passwords.cache_clear()
    assert passwords.check_policy('some other listed password') == 'some other listed password'
    late.write_text('some other listed password\n', encoding='utf-8')
    with pytest.raises(AccountRefusalError) as caught:
        passwords.check_policy('some other listed password')
    assert caught.value.code == 'password_common'


@pytest.mark.asyncio
async def test_signing_in_needs_no_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stored = await passwords.hash_password(GOOD)
    monkeypatch.setattr(passwords, 'COMMON_PASSWORDS_FILE', tmp_path / 'absent.txt')
    passwords._read_common_passwords.cache_clear()
    assert await passwords.verify_password(stored, GOOD) == (True, None)
