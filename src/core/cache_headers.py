"""``Cache-Control`` values for answers that need a signed-in session.

A session-gated answer is ``private``: ``public`` would let a shared cache store a response to an authenticated
request (RFC 9111 section 5.2.2.9, https://www.rfc-editor.org/rfc/rfc9111#section-5.2.2.9; MDN, Cache-Control).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from fastapi import Request
    from fastapi.responses import JSONResponse


# A url that names its bytes by content: they never change, so a browser keeps them a year (RFC 8246).
KEYED_PRIVATE: Final = 'private, max-age=31536000, immutable'
# A url that does not name its bytes: one hour.
UNKEYED_PRIVATE: Final = 'private, max-age=3600'

# A refusal on a share route is kept out of every cache, like the share's own answers: a 404 is
# cacheable by default (RFC 9111 section 4.2.2), and a stored "no such link" must not outlive the link.
NO_STORE: Final = 'no-store'
SHARE_ROUTE_PREFIXES: Final = ('/curation/s/', '/curation/shared/')


def keep_share_refusal_out_of_caches(request: Request, response: JSONResponse) -> JSONResponse:
    """``Cache-Control: no-store`` on a refusal answered under the share routes (a link visitor's
    ``/curation/s/...`` or a recipient's ``/curation/shared...``), unless the answer already has one."""
    path = request.url.path
    if path == '/curation/shared' or path.startswith(SHARE_ROUTE_PREFIXES):
        response.headers.setdefault('Cache-Control', NO_STORE)
    return response
