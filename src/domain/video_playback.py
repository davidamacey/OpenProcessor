"""How a video is played: the decision and the served sentences (INTERFACE 15.4).

Jellyfin's three playback modes (<https://jellyfin.org/docs/general/clients/codec-support/>): *direct
play* (the browser plays the original), *direct stream* (the video stream is copied into a wrapper
the browser opens: the remux) and *transcode* (the video is re-encoded: HLS from the GPU). The
decision follows what the browser said it can play, as Jellyfin's client device profiles do, and
what the server can do right now; it is pure so the order of the rules is one table test.

``decide`` is asked twice with the same rules: by the GET (what to show) and by the POST (the mode
the client asks to prepare is allowed only if the rules would choose it). Every sentence a person
reads is made here and served; a sentence never carries a path or ffmpeg's text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.domain.video_codec import (
    TRANSCODE_TARGET_FAMILY,
    ProbeKey,
    VideoFacts,
    codec_family,
    codec_label,
    needs_remux,
)


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

#: The slowest encode speed (video seconds per wall second) the server assumes until the GPU
#: gate measures it; a video longer than ``7,200 s x`` this is refused before a job starts.
MEDIA_TRANSCODE_MIN_SPEED: Final = 2.0
MEDIA_TRANSCODE_SOFT_LIMIT_S: Final = 7_200
MEDIA_TRANSCODE_MAX_DURATION_S: Final = MEDIA_TRANSCODE_SOFT_LIMIT_S * MEDIA_TRANSCODE_MIN_SPEED

#: The order a plan prefers: the file as it is, then a copy of its streams, then a re-encode.
PREFERENCE: Final[tuple[ProbeKey, ...]] = ('original', 'remux', 'transcode')

Mode = Literal['direct', 'remux', 'transcode', 'none']
Media = Literal['video', 'hls']
Reason = Literal[
    'source_missing',
    'browser_cannot_play',
    'no_encoder',
    'media_service_down',
    'too_long',
    'too_large_for_cache',
    'all_failed',
    'unsupported_input',
]
State = Literal['ready', 'not_started', 'preparing', 'failed']


@dataclass(frozen=True)
class Workers:
    """What the media workers can do now: a live remux consumer, a live proven NVENC encoder."""

    remux: bool
    nvenc: bool


@dataclass(frozen=True)
class Decision:
    """The mode to play with. ``mode='none'`` carries the ``reason`` nothing could be played."""

    mode: Mode
    media: Media | None = None
    reason: Reason | None = None


def decide(
    facts: VideoFacts,
    source_present: bool,
    supported: Collection[str],
    failed: Collection[str],
    workers: Workers,
    fits: Mapping[str, bool],
) -> Decision:
    """Pick the first mode, in :data:`PREFERENCE` order, the browser can play and the server can make.

    ``supported`` holds the probe keys the browser said yes to and the server offered; ``failed``
    the keys that gave no picture; ``fits[mode]`` is whether the prepared version fits the cache
    (one copy of the size rule: ``lifecycle.refuse_size``). A mode the server cannot make now does
    not end the search (the next one may work); when none works the reason is the first mode's.
    """
    if not source_present:
        return Decision('none', reason='source_missing')
    usable = [key for key in PREFERENCE if key in supported and key not in failed]
    blocked: list[Reason] = []
    for key in usable:
        if key == 'original':
            return Decision('direct', 'video')
        if key == 'remux':
            refusal = _remux_refusal(facts, workers, fits)
            if refusal is None:
                return Decision('remux', 'video')
        else:
            refusal = _transcode_refusal(facts, workers, fits)
            if refusal is None:
                return Decision('transcode', 'hls')
        blocked.append(refusal)
    if blocked:
        return Decision('none', reason=blocked[0])
    if supported and all(key in failed for key in supported):
        return Decision('none', reason='all_failed')
    return Decision('none', reason='browser_cannot_play')


def universal_version(facts: VideoFacts) -> Literal['none', 'remux', 'transcode']:
    """The one prepared version every browser plays, for a version made ahead of any request.

    A request names its browser; a version made ahead does not, so it is the one that plays everywhere:
    H.264 (:data:`TRANSCODE_TARGET_FAMILY`, 8-bit, SDR). An H.264 file in a wrapper or with sound a browser
    may refuse is copied (``remux``); HEVC, AV1, VP9, ProRes, 10-bit and HDR (Safari decodes no AV1, Firefox
    no HEVC on most builds) are re-encoded (``transcode``, tone-mapped to SDR); a file already as plain as
    that, and one the scan could not read as a video, need none.
    """
    if facts.container is None:
        return 'none'
    plain = (
        codec_family(facts) == TRANSCODE_TARGET_FAMILY
        and facts.bit_depth in (None, 8)
        and facts.transfer not in ('hlg', 'pq')
    )
    if not plain:
        return 'transcode'
    return 'remux' if needs_remux(facts) else 'none'


def _remux_refusal(facts: VideoFacts, workers: Workers, fits: Mapping[str, bool]) -> Reason | None:
    if facts.container is None:
        return 'unsupported_input'
    if not needs_remux(facts):  # never ProRes: a stream a browser cannot decode is not copied
        return 'browser_cannot_play'
    if not workers.remux:
        return 'media_service_down'
    return None if fits.get('remux', False) else 'too_large_for_cache'


def _transcode_refusal(
    facts: VideoFacts, workers: Workers, fits: Mapping[str, bool]
) -> Reason | None:
    if facts.container is None:
        return 'unsupported_input'
    if not workers.nvenc:
        return 'no_encoder'
    if (facts.duration_s or 0.0) > MEDIA_TRANSCODE_MAX_DURATION_S:
        return 'too_long'
    return None if fits.get('transcode', False) else 'too_large_for_cache'


# --- served sentences -----------------------------------------------------------------------------

_WORKING: Final = 'Preparing this video for your browser'
_REASONS: Final[dict[str, str]] = {
    'source_missing': 'The original video file is missing from its folder.',
    'media_service_down': 'The service that prepares videos for browsers is not running.',
    'too_large_for_cache': 'This video is too large to prepare for your browser here.',
    'all_failed': 'This video could not be played in this browser.',
}
_FAILURES: Final[dict[str, str]] = {
    'unsupported_input': 'This video file could not be read for conversion.',
    'timeout': 'Preparing this video took too long. Try again.',
    'source_unreadable': 'The original video file could not be read.',
    'out_of_space': 'There was no room on the server to prepare this video.',
    'encoder_unavailable': "The server's video encoder is not available right now.",
    'cancelled': 'Preparing this video was cancelled.',
    'job_lost': 'Preparing this video was interrupted. Try again.',
    'store_unavailable': 'The file store could not be reached to prepare this video. Try again.',
}


def _clock(seconds: float) -> str:
    whole = int(seconds)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    return f'{hours}:{minutes:02d}:{secs:02d}' if hours else f'{minutes}:{secs:02d}'


def unavailable_note(reason: Reason, facts: VideoFacts) -> str:
    """The sentence of a video that cannot be played, one per reason."""
    if reason in ('browser_cannot_play', 'no_encoder'):
        label = codec_label(facts)
        what = f"this video's format ({label})" if label else "this video's format"
        if reason == 'browser_cannot_play':
            return f'This browser cannot play {what}.'
        return (
            f'This browser cannot play {what}, and this server has no working video encoder '
            'to convert it.'
        )
    if reason == 'too_long':
        hours = MEDIA_TRANSCODE_MAX_DURATION_S / 3600
        return f'This video is too long to convert here ({hours:g} hours at most).'
    if reason == 'unsupported_input':
        return _FAILURES[reason]
    return _REASONS[reason]


def state_note(
    mode: Mode,
    state: State,
    *,
    ready_s: float | None = None,
    duration_s: float | None = None,
    failure: str | None = None,
) -> str:
    """The sentence of a playable (or preparing, or failed) mode.

    A transcode that has not reported progress yet is queued: the job waits behind another.
    """
    if state == 'failed':
        return _FAILURES.get(failure or '', 'Preparing this video failed. Try again.')
    if state == 'not_started':
        return f'{_WORKING}.'
    if state == 'preparing':
        if mode != 'transcode':
            return _WORKING
        if ready_s is None:
            return 'Waiting for another video to finish preparing'
        if duration_s:
            return f'{_WORKING}: {_clock(ready_s)} of {_clock(duration_s)} ready'
        return f'{_WORKING}: {_clock(ready_s)} ready'
    return 'Playing the original file.' if mode == 'direct' else 'Playing the prepared version.'
