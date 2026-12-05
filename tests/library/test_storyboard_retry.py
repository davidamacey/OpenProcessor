"""When a failed storyboard is made again: backoff in hours, an immediate retry when the stream facts change,
and no retry of a failure the same input always repeats."""

from __future__ import annotations

from _video_fakes import video_row

from src.domain import storyboard_retry as retry
from src.domain.video_codec import facts_of_row


def digest(duration_s: float) -> str:
    return retry.facts_digest(facts_of_row(video_row(duration_s=duration_s)))


def failed(*codes: str | None, gap_s: float = 100_000.0) -> dict[str, retry.Attempt]:
    return {
        retry.attempt_key(1, 'd', n): retry.Attempt(gap_s * (n + 1), code)
        for n, code in enumerate(codes)
    }


def test_a_video_never_tried_starts_its_first_attempt() -> None:
    assert retry.next_attempt(1, 'd', {}, 0.0) == retry.attempt_key(1, 'd', 0)


def test_a_live_attempt_blocks_another() -> None:
    live = {retry.attempt_key(1, 'd', 0): retry.Attempt(None, None)}
    assert retry.next_attempt(1, 'd', live, 10**9) is None


def test_the_waits_are_15_minutes_1_hour_4_hours_then_daily() -> None:
    expected = [900, 3600, 14400, 86400, 86400]
    for n, wait in enumerate(expected, start=1):
        history = {retry.attempt_key(1, 'd', i): retry.Attempt(1000.0, 'timeout') for i in range(n)}
        assert retry.next_attempt(1, 'd', history, 1000.0 + wait - 1) is None, n
        assert retry.next_attempt(1, 'd', history, 1000.0 + wait) == retry.attempt_key(1, 'd', n)


def test_attempts_are_bounded_until_the_facts_change() -> None:
    history = {
        retry.attempt_key(1, 'd', i): retry.Attempt(0.0, 'timeout')
        for i in range(retry.MAX_ATTEMPTS)
    }
    assert retry.next_attempt(1, 'd', history, 10**12) is None


def test_a_failure_the_input_always_repeats_is_not_retried() -> None:
    assert retry.next_attempt(1, 'd', failed('unsupported_input'), 10**12) is None


def test_changed_stream_facts_start_over_at_once() -> None:
    wrong, fixed = digest(770.0), digest(30.0)
    assert wrong != fixed
    history = {retry.attempt_key(1, wrong, 0): retry.Attempt(1000.0, 'unsupported_input')}
    assert retry.next_attempt(1, wrong, history, 1001.0) is None
    assert retry.next_attempt(1, fixed, history, 1001.0) == retry.attempt_key(1, fixed, 0)
    assert retry.attempt_keys(1, fixed)[0] == retry.attempt_key(1, fixed, 0)
    assert len(retry.attempt_keys(1, fixed)) == retry.MAX_ATTEMPTS
