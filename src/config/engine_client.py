"""Who this process is to the frame engine: its name, its secret and the queue class of each call.

The engine's door reads three call entries (``docs/design/v080_rust/37_shared_service_phase0_cards.md``,
B4): ``authorization: Bearer <secret>``, ``op-client`` and ``op-queue-class``. Every call a Python
process makes to the engine passes :func:`engine_headers` as its ``headers=`` (``tritonclient``) or
``metadata=`` (the video engine's stubs); ``tests/test_engine_calls_are_signed.py`` finds a call that
does not. An engine without a door ignores the entries. With no secret file set nothing is sent: a
developer's engine on loopback.

The class of a call is the process's (:data:`QUEUE_CLASS_VAR`, else ``bulk``, else ``interactive``
once the API has declared itself), or the one of :func:`queue_class_scope` around the work that
differs from it (an ingest call, a backfill, a call a person waits on).
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from src.config.env import EnvError, env_choice, env_optional_str, env_str


if TYPE_CHECKING:
    from collections.abc import Iterator


logger = logging.getLogger(__name__)

QueueClass = Literal['live', 'interactive', 'bulk', 'backfill']
QUEUE_CLASSES: tuple[QueueClass, ...] = ('live', 'interactive', 'bulk', 'backfill')

CLIENT_VAR = 'OP_FRAME_ENGINE_CLIENT'
SECRET_FILE_VAR = 'OP_FRAME_ENGINE_CLIENT_SECRET_FILE'  # nosec B105  the name of a variable, not a secret
QUEUE_CLASS_VAR = 'OP_FRAME_ENGINE_QUEUE_CLASS'
DEFAULT_CLIENT = 'openprocessor'
#: The code of everything a refused sign-in ends: an API answer and a job.
REFUSED_CODE = 'engine_credentials_refused'
#: What a person reads on the ``engine_credentials_refused`` 503 and on the job it ends.
REFUSED_MESSAGE = 'The image engine refused this server. Check its client secret and what the engine lets this client do.'
#: The same for the video engine.
VIDEO_REFUSED_MESSAGE = 'The video engine refused this server. Check its client secret and what the engine lets this client do.'


class _Process:
    """What this process is when its environment names no class: a worker (``bulk``), or the API."""

    queue_class: QueueClass = 'bulk'


_PROCESS = _Process()
_SCOPED: ContextVar[QueueClass | None] = ContextVar('op_engine_queue_class', default=None)


def declare_api_process() -> None:
    """The API's calls are ones a person waits on: ``interactive``. Every other process is ``bulk``."""
    _PROCESS.queue_class = 'interactive'


@contextmanager
def queue_class_scope(queue_class: QueueClass) -> Iterator[None]:
    """The engine calls made inside, in this task and the tasks it starts, are of ``queue_class``."""
    token = _SCOPED.set(queue_class)
    try:
        yield
    finally:
        _SCOPED.reset(token)


class _FileVersion(NamedTuple):
    """One version of the secret file: what is read, and what is logged, once."""

    path: str
    stamp: tuple[int, int, int] | None


@lru_cache(maxsize=8)
def _secret(version: _FileVersion) -> str:
    """The secret of one version of the file; ``''`` when it cannot be read, which is logged once
    per version. A call without it is refused by the engine's door."""
    path = version.path
    try:
        secret = Path(path).read_text(encoding='utf-8').strip()
    except (OSError, UnicodeDecodeError) as exc:
        why = type(exc).__name__
    else:
        # A value gRPC cannot carry in metadata is refused here, so no library error ever quotes it.
        if secret and secret.isascii() and secret.isprintable():
            return secret
        why = 'it is empty' if not secret else 'it is not one line of ASCII'
    logger.error('engine_secret_unreadable: the secret file %s cannot be used (%s)', path, why)
    return ''


def _version(path: str) -> _FileVersion:
    try:
        stat = Path(path).stat()
    except OSError:
        return _FileVersion(path, None)
    return _FileVersion(path, (stat.st_mtime_ns, stat.st_size, stat.st_ino))


def require_engine_secret() -> None:
    """For a process start: a secret file that is set must be readable, and the class word known.

    Raises:
        EnvError: it is not; the process does not start.
    """
    env_choice(QUEUE_CLASS_VAR, QUEUE_CLASSES, _PROCESS.queue_class)
    path = env_optional_str(SECRET_FILE_VAR)
    if path is not None and not _secret(_version(path)):
        raise EnvError(SECRET_FILE_VAR, path, 'the secret file cannot be read')


def engine_headers(queue_class: QueueClass | None = None) -> dict[str, str]:
    """``authorization``, ``op-client``, ``op-queue-class`` for one call. The secret is read again
    when its file changes."""
    path = env_optional_str(SECRET_FILE_VAR)
    if path is None:
        return {}
    secret = _secret(_version(path))
    if not secret:
        return {}
    chosen = queue_class or _SCOPED.get()
    return {
        'authorization': f'Bearer {secret}',
        'op-client': env_str(CLIENT_VAR, DEFAULT_CLIENT),
        'op-queue-class': chosen
        or env_choice(QUEUE_CLASS_VAR, QUEUE_CLASSES, _PROCESS.queue_class),
    }


@lru_cache(maxsize=8)
def _report(version: _FileVersion, status: str) -> None:
    logger.error(
        'engine_credentials_refused: the engine answered %s to this client; secret file %s',
        status,
        version.path or f'none ({SECRET_FILE_VAR} is not set)',
    )


def report_refused_sign_in(status: str) -> None:
    """Log that the engine refused this client, once per version of the secret file and status. The
    line names the file and never its content."""
    path = env_optional_str(SECRET_FILE_VAR)
    _report(_version(path) if path else _FileVersion('', None), status)


def refused_words(body: object) -> str:
    """The sentence of an API answer's JSON ``body`` that says an engine refused the server (``detail.error``
    is :data:`REFUSED_CODE`); ``''`` for any other body."""
    detail = body.get('detail') if isinstance(body, dict) else None
    if not isinstance(detail, dict) or detail.get('error') != REFUSED_CODE:
        return ''
    return str(detail.get('message') or REFUSED_MESSAGE)
