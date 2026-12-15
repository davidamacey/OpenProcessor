"""The ``created_by`` writer tags of a human box-geometry edit and of its undo (claims in the claim log)."""

from __future__ import annotations


GEOMETRY_WRITER = 'human:geometry'
GEOMETRY_UNDO_WRITER = 'human:geometry_undo'

__all__ = ['GEOMETRY_UNDO_WRITER', 'GEOMETRY_WRITER']
