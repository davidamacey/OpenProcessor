"""Curation router sub-module: printed books, calendars, prints, collages and contact sheets
(``{L}`` is ``/library`` of a project).

The routes of ``INTERFACE.md`` section 11 are added by lanes L-PD (the documents) and L-PX (the export);
this module holds the tag and the dependency they share. Thin adapters over
:mod:`src.services.library.prints`; every route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends

from src.services.library.scope import require_library


TAG = 'Library prints'
LIBRARY = [Depends(require_library)]
