"""When a failed preparation is made again (pure rules; the prepare-ahead pass applies them).

One rule serves the storyboard and the prepared versions (remux, transcode, preview): after a failure the next
attempt waits :data:`BACKOFF_S` for each failure in turn and then :data:`DAILY_S`; after :data:`MAX_ATTEMPTS` the
video is left alone until its facts change; a failure that the same input will always repeat (:data:`PERMANENT`) is
not retried until the facts change; changed facts (:func:`facts_digest`) start the count again at once.

A storyboard attempt is one job, named by an idempotency key of the video, a digest of the stream facts the scan stored and
of the storyboard method (:func:`storyboard_digest`) and the attempt number, so a new attempt is a new row and a changed
input (the scan stored another duration, size or codec) or a new method of the job starts the count again at once. A prepared version is one ``video_playables`` row that carries its
``attempts`` and the ``facts_digest`` it started with (:func:`playable_retry_due`).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.video_analysis import STORYBOARD_VERSION


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.domain.video_codec import VideoFacts

#: Seconds to wait after the first, second and third failed attempt: 15 minutes, 1 hour, 4 hours.
BACKOFF_S: Final = (15 * 60, 60 * 60, 4 * 60 * 60)
#: The wait after every later failure.
DAILY_S: Final = 24 * 60 * 60
#: Attempts at one set of facts (3 backed-off retries, then a week of daily ones).
MAX_ATTEMPTS: Final = 10
#: Failure codes (``jobs.error_code``) the same input fails with every time.
PERMANENT: Final = frozenset({'unsupported_input'})
KEY_PREFIX: Final = 'video-storyboard'


@dataclass(frozen=True)
class Attempt:
    """What the job table holds of one attempt: when it finished (``None`` while it is queued or running) and
    the failure code it ended with."""

    finished_s: float | None
    error_code: str | None


def wait_over(attempts: int, since_failure_s: float) -> bool:
    """Whether the wait after the ``attempts``-th failure (the first is 1) is over."""
    wait = BACKOFF_S[attempts - 1] if attempts - 1 < len(BACKOFF_S) else DAILY_S
    return since_failure_s >= wait


def playable_retry_due(
    *,
    attempts: int,
    row_digest: str | None,
    digest: str,
    failure: str | None,
    since_failure_s: float,
) -> bool:
    """Whether a failed prepared version is made again now: its facts changed (a ``NULL`` digest counts as
    changed), or the failure can be repeated, the attempts are not used and the wait is over."""
    if row_digest != digest:
        return True
    if failure in PERMANENT or attempts >= MAX_ATTEMPTS:
        return False
    return wait_over(attempts, since_failure_s)


def facts_digest(facts: VideoFacts) -> str:
    """A short digest of the stream facts: equal while the scan stores the same file facts."""
    return hashlib.sha256(repr(facts).encode()).hexdigest()[:12]


def storyboard_digest(facts: VideoFacts) -> str:
    """The digest of a storyboard attempt: the stream facts and :data:`STORYBOARD_VERSION`, so a failure filed as
    final (:data:`PERMANENT`) under an older method of the job does not stop the method in use."""
    return hashlib.sha256(f'{facts!r}|storyboard {STORYBOARD_VERSION}'.encode()).hexdigest()[:12]


def attempt_key(photo_key: int, digest: str, number: int) -> str:
    return f'{KEY_PREFIX}:{photo_key}:{digest}:{number}'


def attempt_keys(photo_key: int, digest: str) -> list[str]:
    """Every key an attempt at these facts can have, to read in one statement."""
    return [attempt_key(photo_key, digest, n) for n in range(MAX_ATTEMPTS)]


def next_attempt(
    photo_key: int, digest: str, history: Mapping[str, Attempt], now_s: float
) -> str | None:
    """The key of the attempt to start now, or ``None`` when one is live, the wait is not over, the failure is
    permanent or the attempts are used."""
    done = 0
    while done < MAX_ATTEMPTS and attempt_key(photo_key, digest, done) in history:
        done += 1
    if done == 0:
        return attempt_key(photo_key, digest, 0)
    if done >= MAX_ATTEMPTS:
        return None
    last = history[attempt_key(photo_key, digest, done - 1)]
    if last.finished_s is None or last.error_code in PERMANENT:
        return None
    if not wait_over(done, now_s - last.finished_s):
        return None
    return attempt_key(photo_key, digest, done)
