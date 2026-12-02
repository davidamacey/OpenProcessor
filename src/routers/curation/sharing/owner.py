"""The owner's side of sharing: ``{L}`` is ``/curation/projects/{project}/library``.

Album shares and their grants, links, partners and shared-people links of one library, for the
library's owner. No route yet: each lane of chapter 15 appends its own (``INTERFACE.md`` section 11).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.services.library.scope import require_library


router = APIRouter(prefix='/library', tags=['Sharing'], dependencies=[Depends(require_library)])
