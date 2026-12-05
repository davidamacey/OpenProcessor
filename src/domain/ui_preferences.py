"""The per-person interface preferences: the allow-list of keys, the shape of each value, and how a
change merges into what is stored (pure; no I/O).

A preference is a choice about how the screens look that should follow the person to every device: the
tile size of each family of grids and which sidebar groups are folded. The stored document is
``users.ui_preferences``, one JSON object, nested by area (``{"tile_size": {...}, "sidebar": {...}}``).
Reading is forgiving, so an older or newer build never breaks a screen: a key outside the list is left
out of the answer and a value of the wrong shape reads as its default. Writing is strict: a key outside
the list or a value of the wrong shape is refused by the wire models (``src/schemas/curation/accounts.py``).

To add a preference: one entry in :data:`DEFAULTS`, its field in the two wire models, and its rule here.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Mapping

TILE_FAMILIES: Final = ('timeline', 'search', 'collections', 'people', 'duplicates', 'workspace')
"""The families of grids that keep their own tile size; the frontend's ``tileLadder.ts`` names the same."""
TILE_RUNGS: Final = 5
"""Rungs of the ladder: 0 the smallest tiles, ``TILE_RUNGS - 1`` the largest."""
DEFAULT_TILE_RUNG: Final = 2

SIDEBAR_GROUP_PATTERN: Final = r'^[a-z][a-z0-9_-]{0,31}$'
MAX_SIDEBAR_GROUPS: Final = 16

DEFAULTS: Final[dict[str, dict[str, Any]]] = {
    'tile_size': dict.fromkeys(TILE_FAMILIES, DEFAULT_TILE_RUNG),
    'sidebar': {'collapsed_groups': []},
}
"""Every area and key with the value a person who never chose reads."""

_GROUP = re.compile(SIDEBAR_GROUP_PATTERN)


def _rung(value: object) -> bool:
    return type(value) is int and 0 <= value < TILE_RUNGS  # a bool is no rung


def _groups(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) <= MAX_SIDEBAR_GROUPS
        and len(set(value)) == len(value)
        and all(isinstance(v, str) and _GROUP.fullmatch(v) for v in value)
    )


def _area(doc: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    area = doc.get(name)
    return area if isinstance(area, dict) else {}


def read(stored: object) -> dict[str, dict[str, Any]]:
    """What a stored document says, over the defaults: every area and key of :data:`DEFAULTS`, each
    from the document when it holds a valid value and from the default otherwise."""
    doc = stored if isinstance(stored, dict) else {}
    tiles = _area(doc, 'tile_size')
    side = _area(doc, 'sidebar')
    return {
        'tile_size': {
            f: tiles[f] if _rung(tiles.get(f)) else DEFAULTS['tile_size'][f] for f in TILE_FAMILIES
        },
        'sidebar': {
            'collapsed_groups': list(side['collapsed_groups'])
            if _groups(side.get('collapsed_groups'))
            else []
        },
    }


def merged(stored: object, changes: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The document with ``changes`` (area, then key, then value) written over what it holds; the keys
    not named keep their value. What is stored is always :func:`read` of the result, so a document
    never holds a key outside the list."""
    now = read(stored)
    for area, keys in changes.items():
        now[area].update(keys)
    return now
