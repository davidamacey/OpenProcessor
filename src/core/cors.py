"""CORS for the API."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi.middleware.cors import CORSMiddleware

from src.config.accounts import account_settings


if TYPE_CHECKING:
    from fastapi import FastAPI


def add_cors(application: FastAPI) -> None:
    """Let a page on an allowed origin call the API with its session cookie.

    The origins are those of ``AccountSettings.allowed_origins`` (the same list the cross-site rule
    of ``src/core/csrf.py`` judges ``Origin`` by): ``OP_PUBLIC_URL``'s origin, the product's own
    loopback ports and ``OP_EXTRA_ORIGINS``. A page on a private-network address or on another
    loopback port gets no allow header, because with ``allow_credentials`` it would make every
    device on the LAN a cross-site request path for the session cookie. Starlette's
    ``CORSMiddleware`` matches the list exactly
    (https://starlette.dev/middleware/#corsmiddleware). ``engine/crates/op_api/src/cors.rs`` applies the
    same rule to the routes the Rust front answers; ``scripts/codegen/cors_cases.py`` holds the two
    equal.
    """
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(account_settings().allowed_origins()),
        allow_credentials=True,
        allow_methods=['*'],
        allow_headers=['*'],
        expose_headers=['X-Request-ID', 'X-Process-Time'],
    )
