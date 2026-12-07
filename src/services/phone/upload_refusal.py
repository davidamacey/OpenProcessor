"""A refusal of an upload hook: a served code, its HTTP status and its sentence.

tusd turns a ``pre-create`` hook answer with ``RejectUpload`` and an ``HTTPResponse`` into the client's
answer (https://tus.github.io/tusd/advanced-topics/hooks/), so a refusal carries the same body every
curation route does: ``{"detail": {"error": <code>, "message": <sentence>}}``.
"""

from __future__ import annotations

import json
from typing import Final, cast

from src.domain import phone_words
from src.schemas.curation.config_common import ErrorCode, error_body
from src.schemas.curation.phone_upload_hooks import HookHTTPResponse


_STATUS: Final[dict[str, int]] = {
    'credential_refused': 401,
    'library_not_writable': 403,
    'device_not_found': 404,
    'upload_original_unknown': 409,
    'upload_role_invalid': 422,
    'invalid_request': 422,
    'digest_mismatch': 422,
    'format_undetected': 422,
    'upload_too_large': 413,
    'photo_too_large': 413,
    'quota_exceeded': 413,
    'storage_unavailable': 503,
}
_WORDS: Final[dict[str, str]] = {
    **phone_words.REFUSAL_WORDS,
    'format_undetected': phone_words.UPLOAD_UNREADABLE_WORDS,
    'storage_unavailable': phone_words.UPLOAD_BUSY_WORDS,
}
RETRY_AFTER_S: Final = 30
"""Sent with a 503: the phone tries again after this many seconds."""


class UploadRefusedError(Exception):
    """An upload the service will not take; ``code`` is a served ``ErrorCode``."""

    def __init__(self, code: str, message: str | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.status = _STATUS[code]
        self.message = message if message is not None else _WORDS[code]

    def to_http_response(self) -> HookHTTPResponse:
        """What tusd sends the client."""
        header = {'Content-Type': 'application/json'}
        if self.status == 503:
            header['Retry-After'] = str(RETRY_AFTER_S)
        body = {'detail': error_body(cast('ErrorCode', self.code), self.message)}
        return HookHTTPResponse(status_code=self.status, body=json.dumps(body), header=header)


def invalid_request(what: str) -> UploadRefusedError:
    """The refusal of an upload whose description is missing or malformed in the part ``what``."""
    return UploadRefusedError('invalid_request', phone_words.upload_request_words(what))
