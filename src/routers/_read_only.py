"""The OpenAPI extension that marks a POST as a read with a structured body.

A preview or a preflight takes its options in a body (a filter, a spec) and writes nothing. The
route passes :data:`READ_ONLY_POST` as ``openapi_extra``; the generated contract then carries
``x-op-read-only: true`` on the operation, which is where the live browser tier reads it to let
the call through its read-only guard (FastAPI, "Path Operation Advanced Configuration").
"""

from __future__ import annotations

from typing import Final


READ_ONLY_POST: Final[dict[str, bool]] = {'x-op-read-only': True}
