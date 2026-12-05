"""Which request paths belong to the share surfaces (chapter 15): a link visitor's routes under
``/curation/s/`` and a recipient's under ``/curation/shared``. The two have no more to tell an anonymous or
second person than their refusal and their data: no server timing, and no answer a cache may keep."""

from __future__ import annotations

from typing import Final


VISITOR_ROOT: Final = '/curation/s/'
RECIPIENT_ROOT: Final = '/curation/shared'
NO_STORE_HEADERS: Final = {'Cache-Control': 'no-store'}
"""What a share refusal carries: a revoked link or a removed person must stop at the next request."""


def is_share_path(path: str) -> bool:
    """``True`` for a path of a link visitor's or a recipient's share route."""
    return path == RECIPIENT_ROOT or path.startswith((VISITOR_ROOT, f'{RECIPIENT_ROOT}/'))
