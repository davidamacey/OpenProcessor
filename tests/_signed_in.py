"""The owner principal every route test is signed in as (``tests/conftest.py``, ``_signed_in_as_owner``).

No ``from __future__ import annotations`` here: FastAPI reads ``request: Request`` from the real
annotation, and a string annotation that does not resolve in this module would make it a query
parameter (a 422 on every request).
"""

from fastapi import Request

from src.core.auth import Principal
from src.domain.access import SCOPES


OWNER = Principal(
    kind='user',
    scopes=frozenset(SCOPES),
    user_key=1,
    role='admin',
    is_owner=True,
    session_key=1,
    auth_method='password',
    reauth_fresh=True,
)


async def as_owner(request: Request) -> None:
    """Replaces ``authenticate``: the request acts as the install owner with every scope."""
    request.state.principal = OWNER
