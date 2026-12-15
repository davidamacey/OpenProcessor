"""Typed stand-ins for the objects a unit test hands to code that declares a real one.

``typing.cast`` is the documented way to tell the checker a value is of a type it cannot see
(https://docs.python.org/3/library/typing.html#typing.cast); it does nothing at run time. A test that passes
``None`` or a small fake where code declares ``AsyncSession`` or ``JobContext`` says so here, once, instead of
silencing the checker on every call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from contextlib import AbstractAsyncContextManager
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claim_payloads import Payload
    from src.tasks.runtime.context import JobContext


def fake_session(value: Any = None) -> AsyncSession:
    """``value`` (default ``None``) as the session a function under test takes but never touches or reads through a fake."""
    return cast('AsyncSession', value)


def fake_job_context(value: Any) -> JobContext:
    """``value``, a fake of the context a job function takes, as that context."""
    return cast('JobContext', value)


def fake_as[T](kind: type[T], value: object) -> T:
    """``value``, a small fake or ``None`` a test passes where code declares ``kind``, as that type.

    ``kind`` only names the type for the checker; nothing is checked or converted at run time.
    """
    del kind
    return cast('T', value)


def one_row(cursor: Any) -> tuple[Any, ...]:
    """The one row ``cursor`` fetched; a test that expects a row fails here, not on ``None[0]``."""
    row = cursor.fetchone()
    assert row is not None, 'the query returned no row'
    return tuple(row)


def fastapi_app(client: TestClient) -> FastAPI:
    """The ``FastAPI`` app behind ``client`` (``TestClient.app`` is typed as a bare ASGI callable)."""
    return cast('FastAPI', client.app)


def as_async_mock(value: object) -> AsyncMock:
    """``value``, an attribute a test replaced with an ``AsyncMock``, as that mock (to read its calls)."""
    return cast('AsyncMock', value)


def payload_as[P: Payload](kind: type[P], payload: Payload) -> P:
    """``payload`` narrowed to the claim payload class ``kind``; a different class fails the test here."""
    assert isinstance(payload, kind), type(payload)
    return payload


def stub_attr(target: object, name: str, value: object) -> None:
    """Shadow ``target.name`` (a method or an attribute the declared type does not have) with ``value``.

    For a throwaway object a test built itself; use ``monkeypatch.setattr`` for anything shared.
    """
    vars(target)[name] = value


def await_kwargs(value: object) -> Mapping[str, Any]:
    """The keyword arguments of the last await of ``value``, an ``AsyncMock``; fails if it was never awaited."""
    call = as_async_mock(value).await_args
    assert call is not None, 'the mock was never awaited'
    return call.kwargs


def fake_session_factory(
    value: object = None,
) -> Callable[[], AbstractAsyncContextManager[AsyncSession]]:
    """``value`` (default ``None``) as the session factory a function under test takes but never opens a session from."""
    return cast('Callable[[], AbstractAsyncContextManager[AsyncSession]]', value)
