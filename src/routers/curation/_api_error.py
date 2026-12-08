"""HTTP error builders for the curation routers.

Every project or config route raises through :func:`api_error`, never a bare
string ``detail``: one stable shape (``{"detail": ConfigErrorDetail}``) for the
frontend to parse everywhere. Services do not build ``HTTPException``; they
raise :class:`~src.core.exceptions.RequestRejectedError`, which the app answers with
the same body.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

from src.schemas.curation.config_common import ActiveRef, ErrorCode, error_body
from src.services.curation.bulk_ingest.object_store import (
    S3NotAllowedError,
    StoreBucketRefusedError,
)


if TYPE_CHECKING:
    from src.services.curation.identity_text_mode import IdentityTextOffError


def api_error(status: int, code: ErrorCode, message: str, **fields: Any) -> HTTPException:
    """Build ``HTTPException(status, {"detail": ConfigErrorDetail})`` with only the
    top-level fields the code carries."""
    return HTTPException(status_code=status, detail=error_body(code, message, **fields))


def identity_text_off_error(exc: IdentityTextOffError) -> HTTPException:
    """The 400 ``identity_text_off`` for a request that needs text on objects while the project's
    effective mode is ``off`` (a text search, an export that carries the readings)."""
    return HTTPException(status_code=400, detail={'error': exc.code, 'message': str(exc)})


def s3_refused(exc: S3NotAllowedError, **fields: Any) -> HTTPException:
    """The 422 for a bucket or key the allow list refuses: ``store_bucket_refused`` for the
    store's own bucket, else ``s3_not_allowed``."""
    code: ErrorCode = (
        'store_bucket_refused' if isinstance(exc, StoreBucketRefusedError) else 's3_not_allowed'
    )
    return api_error(422, code, str(exc), **fields)


def active_conflict_error(what: str, current: dict[str, Any] | None) -> HTTPException:
    """The 409 for every activation compare-and-set miss. The message spells out
    the ``expected_active`` shape so a caller that omitted it (or sent the wrong
    shape) can fix the request without reading the schema; ``current`` is what
    to echo back."""
    return api_error(
        409,
        'active_conflict',
        f'{what} does not match expected_active; send expected_active as '
        '{"name": <string or null>, "revision": <integer or null>} equal to `current` '
        '(omit it, or send null name, only when nothing is active)',
        current=ActiveRef(**current) if current else None,
    )


def revision_conflict_error(name: str, current_revision: int | None) -> HTTPException:
    """The 409 for every optimistic-concurrency miss on a revisioned document."""
    return api_error(
        409,
        'revision_conflict',
        f'{name!r} changed since you loaded it',
        current_revision=current_revision,
    )


def unknown_revision_error(name: str, revision: int) -> HTTPException:
    return api_error(404, 'unknown_revision', f'{name!r} has no revision {revision}')
