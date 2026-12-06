"""The id check and the 404 every library route of one video or one track answers with.

The wire id of a video or a track is a UUID; text that is not one is a 404 as an id the library does not
hold is, so a caller cannot tell the two apart.
"""

from __future__ import annotations

import uuid

from fastapi import HTTPException

from src.domain.wire_ids import parse_dashed, parse_wire
from src.routers.curation._api_error import api_error


def missing(kind: str, wire_id: str) -> HTTPException:
    """The 404 for a ``kind`` (``video``, ``track``) this library does not hold."""
    return api_error(404, 'not_found', f'no {kind} {wire_id!r} in this library')


def wire_uuid(kind: str, wire_id: str) -> uuid.UUID:
    """The UUID of ``wire_id``; a 404 (:func:`missing`) when it is not one. A video travels as its ``image_id``
    (32 hex digits, the id every tile carries); a track or a caption as a dashed id."""
    parsed = parse_wire(wire_id) if kind == 'video' else parse_dashed(wire_id)
    if parsed is None:
        raise missing(kind, wire_id)
    return parsed
