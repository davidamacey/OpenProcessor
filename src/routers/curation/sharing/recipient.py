"""What a signed-in recipient reads: ``{R}`` is ``/curation/shared``.

Albums shared with the person, their photos and pictures, the activity of an album, and the libraries
shared as a partner. No route yet: lanes L-AL, L-AC, L-PA and L-CP append theirs.
"""

from __future__ import annotations

from fastapi import APIRouter


router = APIRouter(prefix='/shared', tags=['Sharing: shared with me'])
