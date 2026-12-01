"""Curation router sub-module: what is in a video (``{L}`` is ``/library`` under the bound project).

Chapter 14 adds its routes here, each by the lane that builds it (``INTERFACE.md`` section 11):

- ``POST {L}/videos/analyse``                 re-analyse the chosen videos (``JobRefWire``)
- ``GET  {L}/videos/{image_id}/moments``      ``VideoMoments``
- ``GET  {L}/videos/{image_id}/people``       ``VideoPeople``
- ``PUT  {L}/videos/{image_id}/trim``         ``VideoTrimEdit`` in, ``VideoDetail`` out
- ``POST {L}/videos/{image_id}/clip``         ``VideoClipRequest`` in, ``JobRefWire`` out (202)
- ``GET  {L}/videos/{image_id}/clip``         ``VideoClipState``

Thin adapters over services; every route needs a library project (409 ``project_not_library``)
and checks the locked folder where it resolves the video (``INTERFACE.md`` fact 19).
"""

from __future__ import annotations

from fastapi import Depends

from src.services.library.scope import require_library


TAG = 'Library video analysis'
LIBRARY = [Depends(require_library)]
