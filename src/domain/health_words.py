"""The words of the health report: a section title for each kind of finding, and the sentence of each finding.

Pure. The nightly check stores a finding as a kind, a path, a photo and a small ``detail`` document (names and
short hashes); the sentence is made here when a page is served, so a wording change reaches findings already
stored and the frontend holds no word of it.
"""

from __future__ import annotations

import posixpath
from typing import TYPE_CHECKING, Final

from src.domain.video_words import REFUSAL_WORDS


if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

KIND_LABELS: Final[dict[str, str]] = {
    'unknown_file': 'Files that are not in your library',
    'missing_original': 'Originals that are missing',
    'checksum_mismatch': 'Originals that changed',
    'orphan_derived': 'Leftover generated files',
    'root_unmounted': 'Folders that are not connected',
}

UNKNOWN_KIND_LABEL: Final = 'Other findings'
"""The title of a kind this build has no words for; a database check keeps stored kinds inside the list."""

NOT_RUN_YET: Final = 'The check has not run yet. It runs every night, or press Run now.'
NOTHING_OPEN: Final = 'Nothing needs attention.'

DETAIL_NAME: Final = 'name'
DETAIL_WHERE: Final = 'where'
DETAIL_EXPECTED: Final = 'expected'
DETAIL_FOUND: Final = 'found'
DETAIL_AREA: Final = 'area'
DETAIL_SAME_AS: Final = 'same_as'
DETAIL_WAITING: Final = 'waiting'
DETAIL_REFUSED: Final = 'refused'
"""The refusal word (``REFUSAL_WORDS``) of a video the library could not take in."""
FOLDER: Final = 'folder'
STORE: Final = 'store'
SHORT_HASH: Final = 12
"""Hex digits of a hash kept in a finding's detail: enough to tell two contents apart, short enough to read."""


def kind_label(kind: str) -> str:
    return KIND_LABELS.get(kind, UNKNOWN_KIND_LABEL)


def file_name(path: str | None) -> str:
    """The last part of a path (the whole text when it has no ``/``)."""
    return posixpath.basename(path or '') or (path or '')


def _name(path: str | None, detail: Mapping[str, Any]) -> str:
    named = detail.get(DETAIL_NAME)
    return str(named) if named else file_name(path)


def _unknown_sentence(name: str, detail: Mapping[str, Any]) -> str:
    if (why := REFUSAL_WORDS.get(str(detail.get(DETAIL_REFUSED)))) is not None:
        return f'{name} was not imported. {why}'
    if detail.get(DETAIL_WAITING):
        return (
            f'{name} is waiting to be imported: it was changed a moment ago, so the library '
            'leaves it until it stops changing.'
        )
    return f'{name} is in your folder but not in your library.'


def refusal_of(detail: Mapping[str, Any]) -> str | None:
    """The refusal word the check stored for a video it could not take in (a word ``REFUSAL_WORDS`` has)."""
    word = detail.get(DETAIL_REFUSED)
    return str(word) if word in REFUSAL_WORDS else None


def sentence_of(kind: str, path: str | None, detail: Mapping[str, Any]) -> str:
    """The sentence of one finding, from what the check stored."""
    name = _name(path, detail)
    if kind == 'unknown_file':
        return _unknown_sentence(name, detail)
    if kind == 'missing_original':
        place = 'the library store' if detail.get(DETAIL_WHERE) == STORE else 'your folder'
        return f'The original of {name} is not in {place} any more.'
    if kind == 'checksum_mismatch':
        if other := detail.get(DETAIL_SAME_AS):
            return (
                f'The file {name} now holds the same picture as {other}, which is already in your '
                'library, so it was not imported again. Nothing was merged or deleted.'
            )
        return f'The file {name} changed since it was added.'
    if kind == 'orphan_derived':
        area = str(detail.get(DETAIL_AREA) or 'generated files')
        return f'Stored {area} of a photo that is not in your library were left behind ({name}).'
    if kind == 'root_unmounted':
        return f'{name} is not connected, so its files were not checked.'
    return f'{name}: {kind}.'


def report_sentence(open_count: int, *, capped: bool, ever_run: bool) -> str:
    """The sentence at the top of the report: how many findings need a look."""
    if open_count == 0:
        return NOTHING_OPEN if ever_run else NOT_RUN_YET
    shown = f'{open_count:,}+' if capped else f'{open_count:,}'
    return f'{shown} problem needs a look.' if open_count == 1 else f'{shown} problems need a look.'


def short_hash(digest: bytes | str | None) -> str | None:
    """The first :data:`SHORT_HASH` hex digits of a SHA-256 (bytes or hex), ``None`` for no hash."""
    if digest is None:
        return None
    text = digest.hex() if isinstance(digest, bytes) else digest
    return text[:SHORT_HASH]
