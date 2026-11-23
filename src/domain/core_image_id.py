"""The ``image_id`` the core routes put on the wire.

A client that sent its own id gets it back (the library stores it as ``photos.source_identifier``);
a photo sent without one is named by its content (the 32-hex ``photos.image_id``).
"""

from __future__ import annotations


def core_image_id(source_identifier: str | None, image_id: str) -> str:
    """The client's id when the photo has one, else the content id."""
    return source_identifier or image_id
