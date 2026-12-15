"""Typed stand-ins for the objects a unit test hands to code that declares a real one.

``typing.cast`` is the documented way to tell the checker a value is of a type it cannot see
(https://docs.python.org/3/library/typing.html#typing.cast); it does nothing at run time. A test that passes
``None`` or a small fake where code declares ``AsyncSession`` or ``JobContext`` says so here, once, instead of
silencing the checker on every call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from fastapi import Response


if TYPE_CHECKING:
    from fastapi import HTTPException
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext


def fake_session(value: Any = None) -> AsyncSession:
    """``value`` (default ``None``) as the session a function under test takes but never touches or reads through a fake."""
    return cast('AsyncSession', value)


def fake_job_context(value: Any) -> JobContext:
    """``value``, a fake of the context a job function takes, as that context."""
    return cast('JobContext', value)


def fake_arg(value: Any) -> Any:
    """``value``, a small fake or ``None``, for a parameter whose declared type the test does not build.

    Use it where the code under test never reads the argument, or reads only what the fake has; a test that needs
    the real type builds it instead.
    """
    return value


def present[T](value: T | None) -> T:
    """``value`` narrowed to not ``None``; the test fails on the spot when the code under test returned nothing."""
    assert value is not None
    return value


def error_code(refusal: HTTPException) -> str:
    """The ``error`` code of a refusal whose ``detail`` is the ``{'error': code, ...}`` body the library routes raise."""
    return cast('dict[str, Any]', refusal.detail)['error']


def blank_response() -> Response:
    """The sub-response FastAPI hands a route: no status code set, so a test sees whether the route sets one."""
    response = Response()
    cast('Any', response).status_code = None
    return response
