"""What a lookup of a person's API keys returns (chapter 13): plain values the repository builds and the
service and the route read. No secret is ever one of them: a key is shown by its eight-character prefix."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import datetime as dt


@dataclass(frozen=True, slots=True)
class KeyRow:
    """A person's key as listed: no secret, only the prefix that names it."""

    key_key: int
    id: uuid.UUID
    name: str
    prefix: str
    scopes: list[str]
    project_id: uuid.UUID | None
    project_name: str | None
    created_at: dt.datetime
    last_used_at: dt.datetime | None
    expires_at: dt.datetime | None
    revoked_at: dt.datetime | None


@dataclass(frozen=True, slots=True)
class OwnedLibrary:
    """A library or workspace the person owns, for the optional limit of a key."""

    id: uuid.UUID
    display_name: str
