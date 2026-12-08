"""When a failed storyboard is made again: backoff in hours, an immediate retry when the stream facts change,
and no retry of a failure the same input always repeats."""

from __future__ import annotations

from _video_fakes import video_row

from src.db.repos.video_playables import PlayableRow
from src.domain import prepare_retry as retry
from src.domain.video_codec import facts_of_row
from src.services.library.video import lifecycle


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


def due(**over: object) -> bool:
    args: dict = {
        'attempts': 1,
        'row_digest': 'd',
        'digest': 'd',
        'failure': 'timeout',
        'since_failure_s': 0.0,
    }
    return retry.playable_retry_due(**{**args, **over})


def test_a_failed_version_waits_the_same_schedule_as_a_storyboard() -> None:
    for attempts, wait in enumerate([900, 3600, 14400, 86400, 86400], start=1):
        assert not due(attempts=attempts, since_failure_s=wait - 1)
        assert due(attempts=attempts, since_failure_s=wait)


def test_a_failed_version_stops_at_the_attempt_bound_and_for_a_permanent_failure() -> None:
    assert not due(attempts=retry.MAX_ATTEMPTS, since_failure_s=10**9)
    assert not due(failure='unsupported_input', since_failure_s=10**9)


def test_changed_facts_or_an_unknown_digest_retry_a_version_at_once() -> None:
    assert due(row_digest='old', failure='unsupported_input', attempts=retry.MAX_ATTEMPTS)
    assert due(row_digest=None)


def _row(**over: object):
    base: dict = {
        'playable_key': 1,
        'state': 'failed',
        'job_id': None,
        'job_status': None,
        'ready_s': None,
        'bytes': 0,
        'failure': 'unsupported_input',
        'dead': False,
        'since_update_s': 1.0,
        'attempts': 1,
        'facts_digest': 'd',
    }
    return PlayableRow(**{**base, **over})


def test_a_request_replaces_a_recent_failure_when_the_facts_changed() -> None:
    assert not lifecycle._restartable(_row(), 'd')
    assert lifecycle._restartable(_row(), 'other')
    assert not lifecycle._restartable(_row(state='ready', failure=None), 'other')


def test_a_storyboard_that_failed_under_an_older_storyboard_method_is_tried_again() -> None:
    """``unsupported_input`` is final for the same input, but a storyboard failed under an older method of the
    job is not the same attempt: w34c's sidecar Sintel clips failed before the NVDEC chain and were never tried
    again, while the same clips in another folder, re-analysed, got their storyboards."""
    facts = facts_of_row(video_row(duration_s=30.0))
    old = retry.attempt_key(1, retry.facts_digest(facts), 0)
    history = {old: retry.Attempt(1000.0, 'unsupported_input')}
    digest_now = retry.storyboard_digest(facts)
    assert digest_now != retry.facts_digest(facts)
    assert retry.next_attempt(1, digest_now, history, 1000.0) == retry.attempt_key(1, digest_now, 0)
    final = {retry.attempt_key(1, digest_now, 0): retry.Attempt(1000.0, 'unsupported_input')}
    assert retry.next_attempt(1, digest_now, final, 10**9) is None  # final for the method in use
