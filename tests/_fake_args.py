"""Typed stand-ins for the objects a unit test hands to code that declares a real one.

``typing.cast`` is the documented way to tell the checker a value is of a type it cannot see
(https://docs.python.org/3/library/typing.html#typing.cast); it does nothing at run time. A test that passes
``None`` or a small fake where code declares ``AsyncSession`` or ``JobContext`` says so here, once, instead of
silencing the checker on every call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext


def fake_session(value: Any = None) -> AsyncSession:
    """``value`` (default ``None``) as the session a function under test takes but never touches or reads through a fake."""
    return cast('AsyncSession', value)


def fake_job_context(value: Any) -> JobContext:
    """``value``, a fake of the context a job function takes, as that context."""
    return cast('JobContext', value)


def fake_as[T](kind: type[T], value: object) -> T:
    """``value``, a stand-in object or ``None``, as the ``kind`` a function under test declares (``fake_as(Path, None)``)."""
    return cast('T', value)
