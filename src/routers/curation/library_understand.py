"""Curation router sub-module: understanding what a person types (the understood sentence, the
question, the look-up).

Chapter 10's lanes append their routes here: ``GET {L}/search/understand``, ``POST {L}/search/ask`` and
its read, ``POST {L}/photos/{image_id}/lookup`` and its read. Each is a thin adapter over one service
function; the paths are literal beside ``{L}/search``, so each resolves to its own handler.
"""

from __future__ import annotations

from src.routers.curation._common import router


__all__ = ['router']
