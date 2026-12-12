"""The served words of the imports page and of an import batch's answer (UX rule 3.9: the screen renders
these, it decides none). Source and subject words are keyed by the wire's closed lists."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SOURCE_LABELS: Final[Mapping[str, str]] = {
    'takeout': 'Google Takeout',
    'immich': 'Immich',
    'apple_photos': 'Apple Photos',
    'phone': 'Phone',
}
SUBJECT_LABELS: Final[Mapping[str, str]] = {
    'photo': 'Photo',
    'album': 'Album',
    'person': 'Person',
}

LIST_SENTENCE = (
    'Imports run from the command line, outside this page. Run an import again to bring in changes: '
    'what is already in stays as it is, and what you changed here is kept.'
)
EMPTY_SENTENCE = 'Bring in a Google Takeout or an Immich library from the command line; the guide shows the steps.'
PERSON_REFUSED = 'People are not imported by name: a named person comes in through face regions.'
NOT_IN_LIBRARY = 'This photo is not in the library: bring the file in first, then send its details.'
REF_REUSED = (
    'This id was imported for another photo before: the source gave it to a different file.'
)
ALBUM_NAME_SHOWN = 80
"""The most characters of an album's source id a sentence quotes."""


def unknown_album(album_ref: str) -> str:
    """The refusal of a photo that names an album the batch did not send, with the album named so a client that
    forgot to send it can see which one."""
    shown = (
        album_ref if len(album_ref) <= ALBUM_NAME_SHOWN else album_ref[:ALBUM_NAME_SHOWN] + '...'
    )
    return f'This item names the album "{shown}", which was not sent: send the album before its photos.'


NO_ZONE = (
    '{n} photo times came with no time zone and are shown as a floating wall clock; '
    'the library cannot say which instant they are.'
)


def batch_sentence(
    *, written: int, unchanged: int, kept: int, refused: int, no_zone: int = 0
) -> str:
    """The one line an import batch answers with: only the counts that are not zero."""
    parts: list[str] = []
    if written:
        parts.append(f'{written:,} changed')
    if unchanged:
        parts.append(f'{unchanged:,} already up to date')
    if kept:
        parts.append(f'{kept:,} kept your change')
    if refused:
        parts.append(f'{refused:,} not imported')
    if not parts:
        return 'Nothing to import.'
    line = _join(parts) + '.'
    return f'{line} {NO_ZONE.format(n=f"{no_zone:,}")}' if no_zone else line


def _join(parts: Sequence[str]) -> str:
    return ', '.join(parts)
