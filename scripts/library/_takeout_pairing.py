"""Which metadata file belongs to which photo in a Google Takeout folder (research note RN9c).

Pure: it takes the names of one folder's files (and, for the last rule, a reader of a metadata file's
``title``) and answers which metadata file a media file has, or why none. Six rules, in order; a rule that
finds more than one candidate matches nothing and the file is reported, never guessed.

1. ``<media>.supplemental-metadata.json``, then ``<media>.json``.
2. The name Takeout cut: the sidecar name is capped at 51 characters with ``.json`` (46 before it), and the
   ``supplemental-metadata`` part can be cut anywhere (``.supplemental-metad.json``, ``.s.json``).
3. The counter moved: ``IMG_3479(1).JPG`` takes ``IMG_3479.JPG(1).json`` or
   ``IMG_3479.JPG.supplemental-metadata(1).json`` (and the cut forms of the latter).
4. An edited copy has no sidecar of its own and uses the original's: its name is another media file's name
   with ``-<word>`` before the extension. The word is translated by the account's language, so it is learned
   from the folder (the original must be there), never listed.
5. A metadata file whose ``title`` equals the media file's name (a shortened media name).
6. No match: the file is still ingested by the product, no claim is made, and the report lists it.

Google gives no schema for the format; the names come from the open tools RN9c lists (docs/research/
import_takeout_immich.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Callable, Collection

SUPPLEMENTAL: Final = 'supplemental-metadata'
SIDECAR_NAME_MAX: Final = 51
"""Takeout caps a metadata file's whole name, ``.json`` included, at this many characters."""
_COUNTER: Final = re.compile(r'^(?P<stem>.*)\((?P<n>\d+)\)(?P<ext>\.[^./]+)$')
_EDITED: Final = re.compile(r'^(?P<stem>.+)-(?P<word>[^\W\d_]{2,20})(?P<ext>\.[^./]+)$')
RULES: Final = ('exact', 'cut', 'counter', 'edited', 'title')


@dataclass(frozen=True)
class Pairing:
    """The answer for one media file: the metadata file and the rule that found it, or the reason it has none."""

    sidecar: str | None
    rule: str | None = None
    reason: str | None = None
    """``none`` (no rule found one) or ``ambiguous`` (a rule found several); set only when ``sidecar`` is None."""


def _cut(name: str) -> str:
    return f'{name}.{SUPPLEMENTAL}'[: SIDECAR_NAME_MAX - len('.json')] + '.json'


def _prefix_forms(base: str, counter: str, jsons: Collection[str]) -> list[str]:
    """The metadata files named ``<base>.<a prefix of supplemental-metadata><counter>.json``."""
    found = []
    for size in range(1, len(SUPPLEMENTAL)):
        name = f'{base}.{SUPPLEMENTAL[:size]}{counter}.json'
        if name in jsons:
            found.append(name)
    return found


def _first(names: list[str]) -> Pairing | None:
    unique = sorted(set(names))
    if not unique:
        return None
    if len(unique) > 1:
        return Pairing(None, reason='ambiguous')
    return Pairing(unique[0])


def _exact(media: str, jsons: Collection[str]) -> Pairing | None:
    for name in (f'{media}.{SUPPLEMENTAL}.json', f'{media}.json'):
        if name in jsons:
            return Pairing(name, 'exact')
    return None


def _by_cut(media: str, jsons: Collection[str]) -> Pairing | None:
    if (name := _cut(media)) in jsons:
        return Pairing(name, 'cut')
    found = _first(_prefix_forms(media, '', jsons))
    return None if found is None else _tag(found, 'cut')


def _tag(found: Pairing, rule: str) -> Pairing:
    return found if found.sidecar is None else Pairing(found.sidecar, rule)


def _by_counter(media: str, jsons: Collection[str]) -> Pairing | None:
    match = _COUNTER.match(media)
    if match is None:
        return None
    base = f'{match["stem"]}{match["ext"]}'
    counter = f'({match["n"]})'
    for name in (f'{base}{counter}.json', f'{base}.{SUPPLEMENTAL}{counter}.json'):
        if name in jsons:
            return Pairing(name, 'counter')
    found = _first(_prefix_forms(base, counter, jsons))
    return None if found is None else _tag(found, 'counter')


def _original_of(media: str, medias: Collection[str]) -> str | None:
    """The media file this one is the edited copy of: the same name without ``-<word>``."""
    match = _EDITED.match(media)
    if match is None:
        return None
    original = f'{match["stem"]}{match["ext"]}'
    return original if original in medias else None


def pair(
    media: str,
    medias: Collection[str],
    jsons: Collection[str],
    title_of: Callable[[str], str | None],
) -> Pairing:
    """The metadata file of ``media`` among ``jsons``, all of one folder.

    ``title_of(name)`` reads the ``title`` of one metadata file of the folder (rule 5); it is called only
    when rules 1 to 4 found nothing."""
    for rule in (_exact, _by_cut, _by_counter):
        found = rule(media, jsons)
        if found is not None:
            return found
    original = _original_of(media, medias)
    if original is not None:
        for rule in (_exact, _by_cut, _by_counter):
            found = rule(original, jsons)
            if found is not None:
                return _tag(found, 'edited') if found.sidecar else found
    titled = sorted(name for name in jsons if title_of(name) == media)
    if len(titled) == 1:
        return Pairing(titled[0], 'title')
    return Pairing(None, reason='ambiguous' if titled else 'none')
