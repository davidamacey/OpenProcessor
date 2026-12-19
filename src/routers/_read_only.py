"""The OpenAPI extensions the live browser tier reads to treat a POST as something other than a write.

A preview or a preflight takes its options in a body (a filter, a spec) and writes nothing. The
route passes :data:`READ_ONLY_POST` as ``openapi_extra``; the generated contract then carries
``x-op-read-only: true`` on the operation, which is where the live browser tier reads it to let
the call through its read-only guard (FastAPI, "Path Operation Advanced Configuration").

A beacon is a write the product sends on its own as a side effect of viewing (the view beacon that
feeds "rediscover"). The route passes :data:`TELEMETRY_POST`; the contract carries ``x-op-telemetry:
true`` and the live tier answers such a request itself (204) without it reaching the backend, so a
read-only run neither fails on the beacon nor records a view.

A visitor handshake opens the session a page needs before it can read anything, as signing in does: it
writes the visitor's session row and nothing of a library. The route passes :data:`VISITOR_SESSION_POST`;
the contract carries ``x-op-visitor-session: true`` and the live tier lets it through, so the share
pages can be opened read-only.
"""

from __future__ import annotations

from typing import Final


READ_ONLY_POST: Final[dict[str, bool]] = {'x-op-read-only': True}
TELEMETRY_POST: Final[dict[str, bool]] = {'x-op-telemetry': True}
VISITOR_SESSION_POST: Final[dict[str, bool]] = {'x-op-visitor-session': True}
