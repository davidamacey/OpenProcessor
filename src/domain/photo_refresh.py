"""A file edited in place stays the same photo: the pure rules (docs/design/changed_file_same_photo_plan.md).

:func:`decide_path_identity` says what an ingest of a folder file is to the photo already at its key (section 3,
first match wins), and :func:`file_version` names a file's version, one rule for the folder scan and the Rust front.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Sequence

_EPOCH: Final = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_NS_PER_US: Final = 1000
TOUCHED_REFUSAL: Final = 'content_changed_in_place'
PATH_HELD_TWICE: Final = 'path_held_twice'


class PathIdentity(StrEnum):
    NEW = 'new'
    DUPLICATE = 'duplicate'
    TOUCHED = 'touched'
    CONFLICT = 'conflict'
    REFRESH = 'refresh'
    REFUSED = 'refused'


@dataclass(frozen=True)
class AtKeyFacts:
    """What the rules need to know about one photo stored at a file's key."""

    photo_key: int
    source_state: str
    media_kind: str
    source_version: str | None
    created_at: dt.datetime


@dataclass(frozen=True)
class Decision:
    identity: PathIdentity
    photo_key: int | None = None
    """The photo the answer concerns: the holder (duplicate, conflict) or the photo at the key."""
    refusal_kind: str | None = None


def file_version(mtime_ns: int, size: int) -> str:
    """The version of a file: ``"<mtime_ns>:<size>"``, the folder scan's queue key part."""
    return f'{mtime_ns}:{size}'


def _created_ns(created_at: dt.datetime) -> int:
    aware = created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=dt.UTC)
    return (aware - _EPOCH) // dt.timedelta(microseconds=1) * _NS_PER_US


def has_edit_evidence(
    version: str | None,
    mtime_ns: int | None,
    stored_version: str | None,
    stored_created_at: dt.datetime,
) -> bool:
    """Whether the incoming version shows an edit, not a touch alone and not bit rot (section 3).

    A stored version that differs is evidence. A NULL stored version is evidence only when the file's
    mtime is later than the photo's ``created_at``: bit rot keeps the original, older mtime.
    """
    if version is None:
        return False
    if stored_version is not None:
        return version != stored_version
    return mtime_ns is not None and mtime_ns > _created_ns(stored_created_at)


def decide_path_identity(
    *,
    folder_key: bool,
    held_key: int | None,
    at_key: Sequence[AtKeyFacts],
    version: str | None,
    mtime_ns: int | None,
) -> Decision:
    """What an ingest of a file is to the photos holding its bytes and its key; the first match wins."""
    if not folder_key:
        return _held_or_new(held_key)
    present = [a for a in at_key if a.source_state == 'present']
    if len(present) > 1:
        return _held_twice(held_key, present)
    return _one_or_none_at_key(held_key, present[0] if present else None, version, mtime_ns)


def _held_twice(held_key: int | None, present: Sequence[AtKeyFacts]) -> Decision:
    if held_key is not None and any(a.photo_key == held_key for a in present):
        return Decision(PathIdentity.DUPLICATE, held_key)
    return Decision(PathIdentity.REFUSED, refusal_kind=PATH_HELD_TWICE)


def _one_or_none_at_key(
    held_key: int | None, here: AtKeyFacts | None, version: str | None, mtime_ns: int | None
) -> Decision:
    if here is not None and here.media_kind == 'video':
        return Decision(PathIdentity.REFUSED, here.photo_key, TOUCHED_REFUSAL)
    evidence = here is not None and has_edit_evidence(
        version, mtime_ns, here.source_version, here.created_at
    )
    if here is not None and held_key == here.photo_key:
        return Decision(PathIdentity.TOUCHED if evidence else PathIdentity.DUPLICATE, held_key)
    if held_key is not None:
        return Decision(PathIdentity.CONFLICT, held_key)
    if here is None:
        return Decision(PathIdentity.NEW)
    if evidence:
        return Decision(PathIdentity.REFRESH, here.photo_key)
    return Decision(PathIdentity.REFUSED, here.photo_key, TOUCHED_REFUSAL)


def _held_or_new(held_key: int | None) -> Decision:
    if held_key is None:
        return Decision(PathIdentity.NEW)
    return Decision(PathIdentity.DUPLICATE, held_key)
