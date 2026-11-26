"""A file of the store a route answers: its key, its type and the headers that go with it.

A service returns this and never the bytes or a path, so the same answer works for a folder and for
a bucket; ``src.core.store_response`` turns it into the answer the Rust front replaces with the object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class StoredFile:
    """``key`` is Python's form (``store/projects/...``); ``headers`` are the route's own
    (``cache-control``, ``etag``, ``content-disposition``)."""

    key: str
    media_type: str
    headers: Mapping[str, str] = field(default_factory=dict)
