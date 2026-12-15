"""Typed stand-ins for the objects a unit test hands to code that declares a real one.

``typing.cast`` is the documented way to tell the checker a value is of a type it cannot see
(https://docs.python.org/3/library/typing.html#typing.cast); it does nothing at run time. A test that passes
``None`` or a small fake where code declares ``AsyncSession`` or ``JobContext`` says so here, once, instead of
silencing the checker on every call.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, cast

from fastapi import Response


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from contextlib import AbstractAsyncContextManager
    from unittest.mock import AsyncMock

    from fastapi import FastAPI, HTTPException
    from fastapi.testclient import TestClient
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from src.clients.photo_path import PhotoPathClient
    from src.config.projects import ProjectRecord
    from src.db.repos.embedding_spaces import SpaceRow
    from src.db.repos.photo_reads import PhotoSource
    from src.domain.claim_payloads import Payload
    from src.domain.embedding_spaces import ResolvedSpace
    from src.services.curation.bulk_ingest.source_queue import SourceQueue
    from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer
    from src.services.detection.region_text_rules import RegionTextRules
    from src.services.library.meanings.build import Run
    from src.services.library.memories.candidate_types import Producer
    from src.services.near_duplicates.profiles import ActiveProfile
    from src.services.near_duplicates.runs import Env
    from src.services.record.human import GallerySeen
    from src.tasks.runtime.context import JobContext


def fake_session(value: Any = None) -> AsyncSession:
    """``value`` (default ``None``) as the session a function under test takes but never touches or reads through a fake."""
    return cast('AsyncSession', value)


def fake_job_context(value: Any) -> JobContext:
    """``value``, a fake of the context a job function takes, as that context."""
    return cast('JobContext', value)


def fake_space_row(value: Any = None) -> SpaceRow:
    """``value`` (default ``None``) as the ``SpaceRow`` a function under test takes but never reads, or reads only through a fake."""
    return cast('SpaceRow', value)


def fake_source_queue(value: Any = None) -> SourceQueue:
    """``value`` (default ``None``) as the ``SourceQueue`` a function under test takes but never reads, or reads only through a fake."""
    return cast('SourceQueue', value)


def fake_resolved_space(value: Any = None) -> ResolvedSpace:
    """``value`` (default ``None``) as the ``ResolvedSpace`` a function under test takes but never reads, or reads only through a fake."""
    return cast('ResolvedSpace', value)


def fake_region_text_rules(value: Any = None) -> RegionTextRules:
    """``value`` (default ``None``) as the ``RegionTextRules`` a function under test takes but never reads, or reads only through a fake."""
    return cast('RegionTextRules', value)


def fake_paddle_ocr_text_recognizer(value: Any = None) -> PaddleOcrTextRecognizer:
    """``value`` (default ``None``) as the ``PaddleOcrTextRecognizer`` a function under test takes but never reads, or reads only through a fake."""
    return cast('PaddleOcrTextRecognizer', value)


def fake_env(value: Any = None) -> Env:
    """``value`` (default ``None``) as the ``Env`` a function under test takes but never reads, or reads only through a fake."""
    return cast('Env', value)


def fake_photo_path_client(value: Any = None) -> PhotoPathClient:
    """``value`` (default ``None``) as the ``PhotoPathClient`` a function under test takes but never reads, or reads only through a fake."""
    return cast('PhotoPathClient', value)


def fake_active_profile(value: Any = None) -> ActiveProfile:
    """``value`` (default ``None``) as the ``ActiveProfile`` a function under test takes but never reads, or reads only through a fake."""
    return cast('ActiveProfile', value)


def fake_project_record(value: Any = None) -> ProjectRecord:
    """``value`` (default ``None``) as the ``ProjectRecord`` a function under test takes but never reads, or reads only through a fake."""
    return cast('ProjectRecord', value)


def fake_run(value: Any = None) -> Run:
    """``value`` (default ``None``) as the ``Run`` a function under test takes but never reads, or reads only through a fake."""
    return cast('Run', value)


def fake_photo_source(value: Any = None) -> PhotoSource:
    """``value`` (default ``None``) as the ``PhotoSource`` a function under test takes but never reads, or reads only through a fake."""
    return cast('PhotoSource', value)


def fake_uuid(value: Any = None) -> uuid.UUID:
    """``value`` (default ``None``) as the id a function under test takes but never reads."""
    return cast('uuid.UUID', value)


def fake_producer(value: Any = None) -> Producer:
    """``value`` (default ``None``) as the producer of memory candidates a builder takes but never calls."""
    return cast('Producer', value)


def fake_sessionmaker(value: Any = None) -> async_sessionmaker[AsyncSession]:
    """``value`` (default ``None``) as the session factory a function under test takes and calls only through a fake."""
    return cast('async_sessionmaker[AsyncSession]', value)


def fake_gallery_seen(value: Any = None) -> GallerySeen:
    """``value`` (default ``None``) as the read of the gallery a claim builder takes but never reads."""
    return cast('GallerySeen', value)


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


def fake_as[T](kind: type[T], value: object) -> T:
    """``value``, a stand-in object or ``None``, as the ``kind`` a function under test declares (``fake_as(Path, None)``)."""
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
