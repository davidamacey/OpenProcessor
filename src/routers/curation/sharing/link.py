"""What a link visitor reads: ``{V}`` is ``/curation/s``.

Open, password, guest name, the link's photos and pictures, and its zip. No route yet: lane L-SL
appends them.
"""

from __future__ import annotations

from fastapi import APIRouter


router = APIRouter(prefix='/s', tags=['Sharing: links'])
