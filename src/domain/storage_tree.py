"""The layout of the readable tree: where each uploaded original's hard link goes.

A library may keep a second, readable view of its uploaded originals as hard links under
``readable/<project slug>/`` (the originals themselves stay under their content names). The layout is the
library's setting ``storage_tree_template``: a relative path made of literal text and the closed tokens
:data:`TOKENS`. This module only turns a template and a photo's facts into a relative path and settles
two photos that would share one; it reads no file and no row.

A template is refused (:class:`TemplateError`) when it holds a token outside the closed list, ``..``, a
leading ``/`` or ``\\``, an empty folder name, or no ``{filename}`` in its last part. Every value a token
stands for is cleaned so it is one safe path part (no separator, no control character, never a leading dot),
so a file name from a camera or a phone cannot leave the tree.
"""

from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

TOKENS = ('{yyyy}', '{MM}', '{dd}', '{filename}', '{camera}', '{album}')
"""The closed list of tokens (the library setting's check reads the same list)."""
BUCKET_REFUSAL = (
    'The readable folder tree needs the store in a folder on this host. Your store is a bucket, which '
    'has no folders to link.'
)
"""The served sentence for a bucket store (the setting and the build both refuse with it)."""
_DATE_TOKENS = frozenset({'{yyyy}', '{MM}', '{dd}'})
UNDATED = 'undated'
"""A photo with no capture date goes to this folder, whatever the template says about dates."""
NO_CAMERA = 'unknown camera'
NO_ALBUM = 'no album'
TEMPLATE_MAX = 200
SEGMENT_MAX_BYTES = 200
"""A part of a path stays well under the 255 bytes most file systems allow, with room for ``" (99)"``."""
SUFFIX_LIMIT = 10_000
_BRACED = re.compile(r'\{[^{}]*\}')
_UNSAFE = re.compile(r'[\x00-\x1f\x7f/\\<>:"|?*]')
_EXTENSION = re.compile(r'\.[A-Za-z0-9]{1,16}$')


class TemplateError(ValueError):
    """A template the tree refuses; the text says why."""


@dataclass(frozen=True)
class TreeFacts:
    """What one photo says about itself, for the tokens."""

    photo_key: int
    name: str
    """The file name (an upload's ``source_identifier``, or its image id when it has none)."""
    taken_local: dt.datetime | None
    camera: str | None
    album: str | None


def check_template(template: str) -> None:
    """Raise :class:`TemplateError` unless ``template`` is a layout the tree may use."""
    if not template or len(template) > TEMPLATE_MAX:
        raise TemplateError(f'the layout is empty or longer than {TEMPLATE_MAX} characters')
    if '..' in template or template.startswith(('/', '\\')) or '\\' in template:
        raise TemplateError('the layout has no ".." and no absolute path')
    if _UNSAFE.search(template.replace('/', '').replace('{', '').replace('}', '')):
        raise TemplateError('the layout holds a character a file name cannot')
    unknown = sorted({t for t in _BRACED.findall(template) if t not in TOKENS})
    leftover = _BRACED.sub('', template)
    if unknown or '{' in leftover or '}' in leftover:
        raise TemplateError(f'only the tokens {", ".join(TOKENS)} are allowed')
    parts = template.split('/')
    if any(not p or p in {'.', '..'} for p in parts):
        raise TemplateError('every folder of the layout needs a name')
    if '{filename}' not in parts[-1]:
        raise TemplateError('the last part of the layout holds {filename}')


def revision_of(template: str) -> int:
    """A stable number for a layout: a link written under another layout is stale. (CRC-32, kept
    positive so it fits the column's ``integer``.)"""
    return zlib.crc32(template.encode()) & 0x7FFFFFFF


def _clean(value: str, fallback: str) -> str:
    text = unicodedata.normalize('NFC', _UNSAFE.sub('_', value)).strip()
    text = text.rstrip('. ')
    if text.startswith('.'):
        text = '_' + text[1:]
    return _fit(text) if text else fallback


def _fit(text: str) -> str:
    """At most :data:`SEGMENT_MAX_BYTES` UTF-8 bytes, keeping a file's extension."""
    if len(text.encode()) <= SEGMENT_MAX_BYTES:
        return text
    extension = (_EXTENSION.search(text) or [''])[0]
    stem = text[: len(text) - len(extension)]
    room = SEGMENT_MAX_BYTES - len(extension.encode())
    return stem.encode()[:room].decode(errors='ignore') + extension


def _basename(name: str) -> str:
    return re.split(r'[\\/]', name)[-1]


class TreeTemplate:
    """A checked layout; :meth:`render` is its path for one photo."""

    def __init__(self, text: str) -> None:
        check_template(text)
        self.text = text
        self.rev = revision_of(text)
        self._dated = any(t in text for t in _DATE_TOKENS)

    def render(self, facts: TreeFacts) -> str:
        """The photo's relative path, before any collision suffix."""
        name = _clean(_basename(facts.name), 'photo')
        if self._dated and facts.taken_local is None:
            return f'{UNDATED}/{name}'
        values: Mapping[str, str] = {
            '{yyyy}': '' if facts.taken_local is None else f'{facts.taken_local.year:04d}',
            '{MM}': '' if facts.taken_local is None else f'{facts.taken_local.month:02d}',
            '{dd}': '' if facts.taken_local is None else f'{facts.taken_local.day:02d}',
            '{filename}': name,
            '{camera}': _clean(facts.camera or '', NO_CAMERA),
            '{album}': _clean(facts.album or '', NO_ALBUM),
        }
        parts = [_BRACED.sub(lambda m: values[m.group()], part) for part in self.text.split('/')]
        return '/'.join(_fit(p) for p in parts)


def with_suffix(path: str, n: int) -> str:
    """``path`` for the ``n``-th photo of one name: ``a/b.jpg`` is ``a/b (2).jpg`` for 2 (1 is the path)."""
    if n <= 1:
        return path
    folder, _, name = path.rpartition('/')
    extension = (_EXTENSION.search(name) or [''])[0]
    stem = name[: len(name) - len(extension)]
    return f'{folder}/' * bool(folder) + f'{stem} ({n}){extension}'


@dataclass(frozen=True)
class Assignment:
    paths: Mapping[int, str]
    """photo key to its final path, for the photos the holders were enough to settle."""
    need: frozenset[str]
    """Paths to look up before the rest can be settled (a path whose holder is not known yet)."""


def assign(
    ordered: Sequence[tuple[int, str]],
    holders: Mapping[str, int],
    probed: frozenset[str],
) -> Assignment:
    """Give each photo of ``ordered`` (``(photo key, rendered path)``, ascending by key) the first free
    path among ``path``, ``path (2)``, ``path (3)``...

    ``holders`` maps a path to the photo key whose link already holds it and ``probed`` is every path
    whose holder has been looked up (a probed path missing from ``holders`` is free). A path is free for
    a photo when nobody else holds it and no earlier photo of this call took it. A photo whose next
    candidate is not probed is left out and the candidate returned in ``need``; the caller looks it up and
    calls again, so a name shared by many photos is settled in a few rounds, not one per suffix. The same photos and holders always give the same paths: ascending key order decides."""
    taken: dict[str, int] = {}
    paths: dict[int, str] = {}
    need: set[str] = set()
    sharing = Counter(base for _, base in ordered)
    for key, base in ordered:
        for n in range(1, SUFFIX_LIMIT):
            candidate = with_suffix(base, n)
            if candidate not in probed:
                # no photo of this call goes deeper than the number that share the name
                need.update(with_suffix(base, m) for m in range(n, n + sharing[base] + 1))
                break
            if taken.get(candidate, key) == key and holders.get(candidate, key) == key:
                taken[candidate] = key
                paths[key] = candidate
                break
        else:
            msg = f'{SUFFIX_LIMIT} photos share the path {base}'
            raise TemplateError(msg)
    return Assignment(paths, frozenset(need))
