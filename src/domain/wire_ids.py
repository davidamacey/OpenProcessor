"""Wire ids and their stored form (15a section 1, "Wire ids").

A content-derived id travels as 32 lowercase hex digits (``image_id``, ``crop_id``, a face id) and is
stored in a ``uuid`` column: 16 bytes in the row and in every index instead of 33. PostgreSQL accepts the
hyphen-free form as input (https://www.postgresql.org/docs/18/datatype-uuid.html); this module is the
one place that renders it back, so the wire does not change.

The other form an id travels in is the dashed one (``str(uuid)``: a job, a library entity, a link, a
person). Each form has one strict parser here (``parse_wire``, ``parse_dashed``) and one renderer
(``to_wire``, ``to_dashed``); ``uuid.UUID(raw)`` would also take braces, ``urn:uuid:``, upper case and the
other form, so no other module parses a public id (``tests/test_no_adhoc_id_parse.py``).
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterable
from typing import cast


_WIRE = re.compile(r'^[0-9a-f]{32}$')
_DASHED_FORM = r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}'
_DASHED = re.compile(f'^{_DASHED_FORM}$')
_DASHED_WITHIN = re.compile(_DASHED_FORM)


class WireIdError(ValueError):
    """A string that is not a wire id (never stored, never guessed at)."""


def parse_wire(raw: str) -> uuid.UUID | None:
    """The uuid of a hex wire id (32 lowercase hex digits), else ``None``. Nothing else is accepted."""
    return uuid.UUID(hex=raw) if _WIRE.fullmatch(raw) else None


def to_uuid(wire_id: str) -> uuid.UUID:
    found = parse_wire(wire_id)
    if found is None:
        msg = f'not a wire id (32 lowercase hex digits): {wire_id!r}'
        raise WireIdError(msg)
    return found


def to_wire(value: uuid.UUID) -> str:
    return value.hex


def parse_dashed(raw: str) -> uuid.UUID | None:
    """The uuid of a canonical dashed id (36 lowercase characters, the form ``str(uuid)`` renders), else
    ``None``. Braces, ``urn:uuid:``, upper case and the hyphen-free form are not accepted."""
    return uuid.UUID(raw) if _DASHED.fullmatch(raw) else None


def parse_dashed_set(raws: Iterable[object]) -> set[uuid.UUID] | None:
    """The distinct uuids of ``raws`` (each rendered with ``str`` first), or ``None`` when any one of them
    is not a canonical dashed id."""
    found = {parse_dashed(str(raw)) for raw in raws}
    return None if None in found else cast('set[uuid.UUID]', found)


def dashed_ids_in(text: str) -> set[uuid.UUID]:
    """Every dashed id written anywhere in ``text``: what a stored document names by id."""
    return {uuid.UUID(found) for found in _DASHED_WITHIN.findall(text)}


def to_dashed(value: uuid.UUID) -> str:
    """The one renderer of the dashed form of an id (the id of a job, a library entity or a link)."""
    return str(value)


def public_image_id(source_identifier: str | None, image_id: uuid.UUID | str) -> str:
    """The ``image_id`` a core route puts on the wire: the client's own id when the photo came with
    one (stored as ``photos.source_identifier``), else the content id."""
    return source_identifier or (to_wire(image_id) if isinstance(image_id, uuid.UUID) else image_id)
