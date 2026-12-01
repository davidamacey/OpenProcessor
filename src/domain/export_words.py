"""The rules and the words of the zip export: what a zip may hold, what the location choices are
called, and the sentences the routes serve (the frontend holds none of them).

Sizes are decimal (1 MB is 1,000,000 bytes), the same everywhere a size is written. The cap on a
location choice is the library's location policy (``src/domain/location_policy.py``): a library that
stores positions as read allows the first three choices, one that stores them blurred allows blurring or
removing, one that stores none allows only removing. ``strip`` removes more than any of them, so every
policy allows it. An unknown policy fails closed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


ZIP_MAX_PHOTOS: Final = 20_000
ZIP_MAX_BYTES: Final = 100 * 1000**3
ZIP_KEEP_HOURS: Final = 72
ZIP_PROGRESS_EVERY: Final = 100
"""Photos between two progress reports of the job (and the size of one slice of its work)."""

KEEP: Final = 'keep'
COARSE: Final = 'coarse'
DROP: Final = 'drop'
STRIP: Final = 'strip'


@dataclass(frozen=True)
class LocationWords:
    """One location choice: its value on the wire, its label and a sentence that says what it does."""

    value: str
    label: str
    help: str


LOCATION_WORDS: Final = (
    LocationWords(KEEP, 'Keep the place', 'Each copy says where its photo was taken.'),
    LocationWords(
        COARSE,
        'Blur the place',
        'Positions in the copies are rounded to about 1 km, and place names below the city are removed.',
    ),
    LocationWords(DROP, 'Remove the place', 'No position or place name is left in the copies.'),
    LocationWords(
        STRIP,
        'Only the picture',
        'Every detail is removed from the copies. Only the picture, its colour profile and its '
        'orientation are left.',
    ),
)

_ALLOWED: Final = {
    'store': (KEEP, COARSE, DROP, STRIP),
    'store_coarse': (COARSE, DROP, STRIP),
    'drop': (DROP, STRIP),
}

NOT_ALLOWED_BY_POLICY: Final = "The library's location policy does not allow this choice."


def allowed_values(policy: str) -> tuple[str, ...]:
    """The choices ``policy`` allows, most revealing first.

    Raises:
        ValueError: ``policy`` is not a location policy (the caller refuses, never lets data through).
    """
    try:
        return _ALLOWED[policy]
    except KeyError:
        raise ValueError(f'unknown location policy {policy!r}') from None


def size_words(size_bytes: int) -> str:
    """``size_bytes`` as a decimal size: ``950 B``, ``12.4 MB``, ``100 GB``."""
    size = float(size_bytes)
    for unit in ('B', 'KB', 'MB', 'GB'):
        if size < 1000 or unit == 'GB':
            return f'{int(size)} B' if unit == 'B' else f'{size:.1f} {unit}'.replace('.0 ', ' ')
        size /= 1000
    raise AssertionError('unreachable')  # pragma: no cover


def photos_words(count: int) -> str:
    return f'{count:,} photo' if count == 1 else f'{count:,} photos'


def too_many_sentence(n_photos: int, size_bytes: int, *, capped: bool) -> str:
    """The refusal of a selection over the cap, with the counts (``capped``: the count stopped at the cap)."""
    what = (
        f'more than {photos_words(ZIP_MAX_PHOTOS)}'
        if capped
        else f'{photos_words(n_photos)} and {size_words(size_bytes)}'
    )
    return (
        f'That is {what}. One zip holds at most {photos_words(ZIP_MAX_PHOTOS)} '
        f'and {size_words(ZIP_MAX_BYTES)}: choose fewer photos, or make several zips.'
    )


def estimate_sentence(n_photos: int, size_bytes: int) -> str:
    if n_photos == 0:
        return 'None of the selected photos can be put in a zip.'
    return (
        f'The zip will hold {photos_words(n_photos)}, about {size_words(size_bytes)}. '
        f'It is kept for {ZIP_KEEP_HOURS} hours.'
    )


STATE_LABELS: Final = {
    'queued': 'Waiting to start',
    'running': 'Writing the zip',
    'paused': 'Paused',
    'cancelling': 'Stopping',
    'completed': 'Ready',
    'completed_with_errors': 'Ready, with photos left out',
    'failed': 'The zip could not be made',
    'cancelled': 'Cancelled',
    'interrupted': 'Waiting to continue',
    'expired': 'Expired',
}


def state_sentence(
    state: str,
    *,
    n_photos: int,
    progress_photos: int,
    left_out: int,
    size_bytes: int | None = None,
    share: bool = False,
) -> str:
    """The sentence that goes with a zip's state; a finished zip names its size. A share's zip has a
    manifest of counts, so its left-out photos are not listed there (``share``)."""
    if state == 'expired':
        return f'The zip was kept for {ZIP_KEEP_HOURS} hours and is gone. Make it again to download it.'
    if state in {'completed', 'completed_with_errors'}:
        kept = f' It is kept for {ZIP_KEEP_HOURS} hours.'
        if left_out and share:
            return (
                f'{photos_words(left_out)} could not be prepared with fewer details and '
                f'{"is" if left_out == 1 else "are"} not in the zip.{kept}'
            )
        if left_out:
            return (
                f'{photos_words(left_out)} could not be put in the zip and '
                f'{"is" if left_out == 1 else "are"} listed in its manifest.{kept}'
            )
        size = '' if size_bytes is None else f' ({size_words(size_bytes)})'
        return f'The zip is ready{size}.{kept}'
    if state in {'running', 'cancelling'}:
        return f'Writing {progress_photos} of {photos_words(n_photos)}.'
    if state == 'failed':
        return 'Nothing was kept. Your library is not changed. Try again.'
    if state == 'cancelled':
        return 'Cancelled. Your library is not changed.'
    return f'Waiting to write {photos_words(n_photos)}.'


__all__ = [
    'COARSE',
    'DROP',
    'KEEP',
    'LOCATION_WORDS',
    'NOT_ALLOWED_BY_POLICY',
    'STATE_LABELS',
    'STRIP',
    'ZIP_KEEP_HOURS',
    'ZIP_MAX_BYTES',
    'ZIP_MAX_PHOTOS',
    'ZIP_PROGRESS_EVERY',
    'LocationWords',
    'allowed_values',
    'estimate_sentence',
    'photos_words',
    'size_words',
    'state_sentence',
    'too_many_sentence',
]
