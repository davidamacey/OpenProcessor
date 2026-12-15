"""The limiter: windows, keys, the audit row once a minute and the closed-when-down rule."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from limits.errors import StorageError

from src.services.accounts import AccountRefusalError, audit, rate_limits


if TYPE_CHECKING:
    from _world import World


CONTEXT = audit.AuditContext(ip='203.0.113.9')


def test_a_key_never_holds_the_email_and_ignores_case_and_spaces() -> None:
    key = rate_limits.account_key('  Ben@Example.TEST ')
    assert 'ben' not in key.lower()
    assert key == rate_limits.account_key('ben@example.test')
    assert key != rate_limits.account_key('anna@example.test')
    assert len(key) == 32


@pytest.mark.asyncio
async def test_failures_count_and_the_next_attempt_is_refused_with_a_wait(world: World) -> None:
    for _ in range(5):
        await rate_limits.ensure_room('sign_in_account', 'k', context=CONTEXT)
        await rate_limits.record_failure('sign_in_account', 'k')
    with pytest.raises(AccountRefusalError) as caught:
        await rate_limits.ensure_room('sign_in_account', 'k', context=CONTEXT)
    assert (caught.value.status, caught.value.code) == (429, 'too_many_attempts')
    assert caught.value.retry_after is not None
    assert 1 <= caught.value.retry_after <= 60


@pytest.mark.asyncio
async def test_the_per_hour_window_of_the_same_string_also_counts(world: World) -> None:
    """``5/minute;20/hour``: a hit is counted in both windows."""
    limiter = rate_limits._limiter()
    items = rate_limits._items('sign_in_account')
    for _ in range(3):
        await rate_limits.record_failure('sign_in_account', 'slow')
    assert [await limiter.get_window_stats(i, 'slow') for i in items][1].remaining == 17


@pytest.mark.asyncio
async def test_clear_forgets_the_failures(
    world: World,
) -> None:  # smoke: clear forgets the failures
    for _ in range(5):
        await rate_limits.record_failure('sign_in_account', 'k')
    await rate_limits.clear('sign_in_account', 'k')
    await rate_limits.ensure_room('sign_in_account', 'k', context=CONTEXT)


@pytest.mark.asyncio
async def test_a_flood_writes_one_audit_row_a_minute_for_a_limit_and_key(world: World) -> None:
    for _ in range(5):
        await rate_limits.record_failure('step_up_person', '9')
    for _ in range(4):
        with pytest.raises(AccountRefusalError):
            await rate_limits.count('step_up_person', '9', context=CONTEXT)
    assert world.kinds().count('rate_limited') == 1
    assert world.audit[-1]['detail'] == {'limit': 'step_up_person'}


@pytest.mark.asyncio
async def test_different_keys_do_not_share_a_window(
    world: World,
) -> None:  # smoke: different keys do not share a window
    for _ in range(5):
        await rate_limits.record_failure('sign_in_account', 'a')
    await rate_limits.ensure_room('sign_in_account', 'b', context=CONTEXT)


@pytest.mark.asyncio
async def test_every_call_is_503_when_the_storage_is_down(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Down:
        async def hit(self, *_a: object, **_k: object) -> bool:
            raise StorageError(ConnectionError('refused'))

        test = clear = get_window_stats = hit

    monkeypatch.setattr(rate_limits._Process, 'limiter', Down())
    calls = [
        rate_limits.ensure_room('sign_in_account', 'k', context=CONTEXT),
        rate_limits.count('sign_in_requests', 'k', context=CONTEXT),
        rate_limits.record_failure('sign_in_account', 'k'),
        rate_limits.clear('sign_in_account', 'k'),
    ]
    for call in calls:
        with pytest.raises(AccountRefusalError) as caught:
            await call
        assert (caught.value.status, caught.value.code) == (503, 'rate_limiter_unavailable')


def test_the_limiter_is_built_on_the_async_redis_url_with_the_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``async+redis://`` and redis-py, never the ``coredis`` default (RN13 finding 5)."""
    seen: dict[str, object] = {}

    def storage_from_string(url: str, **options: object) -> object:
        seen.update(url=url, **options)
        return object()

    monkeypatch.setattr(rate_limits, 'storage_from_string', storage_from_string)
    monkeypatch.setattr(
        rate_limits.QueueSettings,
        'from_env',
        classmethod(lambda _cls: type('Q', (), {'broker_url': 'redis://:pw@valkey:6379/0'})()),
    )
    rate_limits._build_storage()
    assert seen['url'] == 'async+redis://:pw@valkey:6379/0'
    assert seen['implementation'] == 'redispy'
    assert seen['key_prefix'] == 'op:rl:'
    assert seen['wrap_exceptions'] is True
