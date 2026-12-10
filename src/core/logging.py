"""
Structured logging configuration for the Visual AI API.

Provides:
- JSON-formatted logs for production
- Request correlation IDs (X-Request-ID)
- Structured context in all log messages
- Better error messages with full context
"""

import logging
import os
import re
import sys
from typing import Any

import structlog
from asgi_correlation_id import correlation_id

from src.config.env import env_optional_str
from src.utils.log_redaction import REDACTED, scrub_leaking_lines


# Request-scoped correlation ID: the ContextVar of ``asgi-correlation-id``. The
# ``CorrelationIdMiddleware`` sets it per HTTP request and ``src.tasks.runtime.log_context`` per Celery
# task. Lives behind this module so service-layer code can read it without importing the FastAPI
# app, and background workers can bind it outside the FastAPI process.
request_id_ctx = correlation_id

_SAFE_REQUEST_ID = re.compile(r'[A-Za-z0-9._-]{1,128}')


def is_safe_request_id(value: str) -> bool:
    """A client-supplied ``X-Request-ID`` is logged and echoed, so it must be short and plain."""
    return _SAFE_REQUEST_ID.fullmatch(value) is not None


def get_request_id() -> str:
    """Return the current request ID, or ``'-'`` when unbound."""
    return request_id_ctx.get() or '-'


def add_request_id(
    _logger: Any, _method: str, event_dict: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    """Write the correlation id into every event, including the middleware's own requests."""
    request_id = request_id_ctx.get()
    if request_id and 'request_id' not in event_dict:
        event_dict['request_id'] = request_id
    return event_dict


def add_process_id(
    _logger: Any, _method: str, event_dict: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    """Write the OS process id into every event: eight API workers and every pool child of a job
    worker log to the same stream, and a failure must be traceable to the process that had it
    (its channels, its ExifTool processes, its in-flight calls)."""
    event_dict.setdefault('pid', os.getpid())
    return event_dict


LOG_SOURCE_ENV = 'OP_LOG_SOURCE'
LOG_SOURCE_FIELD = 'log_source'


def add_log_source(
    _logger: Any, _method: str, event_dict: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    """Write the member of the combined ``api`` container that logs (``OP_LOG_SOURCE``, set by that
    member's run script) into every event, so the interleaved lines of its seven writers stay
    attributable. Without the variable nothing is added."""
    source = env_optional_str(LOG_SOURCE_ENV)
    if source:
        event_dict.setdefault(LOG_SOURCE_FIELD, source)
    return event_dict


REDACTED_KEYS = frozenset(
    {
        'text',
        'text_raw',
        'text_frame',
        'text_fold',
        'text_vlm',
        'text_ocr',
        'region_text',
        'identity_text',
        'same_text_as',
        'reading',
        'readings',
        'vlm_reply',
        'model_reply',
    }
)
"""Keys that hold a reading of text on an object, or a model's reply that may hold one: the stored
fields of a reading, the text filters of the crops list and of the library's plate filter, and the replies a reader or a VLM gave."""
_REDACT_DEPTH = 8


def _redacted(value: Any, depth: int) -> Any:
    if depth > _REDACT_DEPTH:
        return REDACTED
    if isinstance(value, dict):
        return {
            k: REDACTED if k in REDACTED_KEYS else _redacted(v, depth + 1) for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redacted(v, depth + 1) for v in value]
    return value


_EXCEPTION_KEYS = frozenset({'exc_info', 'stack_info'})
"""Keys that hold an exception triple or a stack: ``format_exc_info`` reads the tuple as it is (a list is
not an exception triple, so it falls back to ``sys.exc_info()``, which is empty outside an ``except``
block and drops the traceback). Their rendered text is scrubbed by :func:`redact_error_text`."""


def redact_identity_text(
    _logger: Any, _method: str, event_dict: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    """Mask the value of every key that holds a reading, at any depth of the event, so a reading
    never reaches a log line (sink S7 of text on an object). Counts, codes and ids pass; an
    exception triple is passed on whole."""
    return {
        k: REDACTED if k in REDACTED_KEYS else v if k in _EXCEPTION_KEYS else _redacted(v, 1)
        for k, v in event_dict.items()
    }


def redact_error_text(
    _logger: Any, _method: str, event_dict: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    """Scrub every string of the event after the exception is formatted: the message (a stdlib
    record's ``%s`` arguments are already part of it), the formatted traceback and any field that
    carries the text of an error. Runs after ``format_exc_info``; a key-based mask cannot see a
    reading inside a traceback."""
    return {k: scrub_leaking_lines(v) if isinstance(v, str) else v for k, v in event_dict.items()}


class StripQueryString(logging.Filter):
    """Cut the query string from the request line of uvicorn's access log.

    ``uvicorn.access`` logs ``'%s - "%s %s HTTP/%s" %d'`` with the client address, the method, the
    path with its query string, the version and the status as arguments (uvicorn ``--access-log``,
    https://www.uvicorn.org/settings/#logging). A search by text on an object carries the reading in
    the query (``region_text``, ``same_text_as``), and no key-based mask can see it in the line.
    A filter on the logger may change the record it passes on (Python logging, ``Filter.filter``).
    """

    PATH_ARG = 2

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) > self.PATH_ARG:
            path = args[self.PATH_ARG]
            if isinstance(path, str) and '?' in path:
                record.args = (*args[: self.PATH_ARG], path.partition('?')[0], *args[3:])
        return True


class MaskSetupToken(logging.Filter):
    """Mask a secret path segment in the request line of uvicorn's access log.

    ``/curation/auth/setup/<token>`` (and its sub-paths), the page ``/setup/<token>`` and the email
    unsubscribe link ``/curation/notifications/unsubscribe/<token>`` carry a one-time secret in the
    path; anyone who reads the log would hold a way into an account until it is used or expires
    (chapter 13 finding F6; OWASP Logging Cheat Sheet, "Data to exclude": access tokens and other
    secrets are not logged). The Rust front (``engine/crates/op_api/src/middleware/log_path.rs``) and the
    nginx log (``frontend/nginx.conf``) mask the same segments.
    Same hook as :class:`StripQueryString`: the filter changes the record's arguments.
    """

    PATH_ARG = 2
    TOKEN = re.compile(r'(/(?:setup|unsubscribe)/)[^/?#\s]+')
    MASK = '***'

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) > self.PATH_ARG:
            path = args[self.PATH_ARG]
            if isinstance(path, str):
                masked = self.TOKEN.sub(rf'\1{self.MASK}', path)
                if masked != path:
                    record.args = (*args[: self.PATH_ARG], masked, *args[self.PATH_ARG + 1 :])
        return True


ACCESS_LOGGER = 'uvicorn.access'


def configure_logging(json_logs: bool = True, log_level: str = 'INFO') -> None:
    """
    Configure structured logging for the application.

    Args:
        json_logs: If True, output JSON logs. If False, use console format.
        log_level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    # Configure standard library logging
    logging.basicConfig(
        format='%(message)s',
        stream=sys.stdout,
        level=getattr(logging, log_level.upper()),
    )

    # Shared pre-chain processors. These run for BOTH structlog calls and
    # foreign (stdlib logging) records before the final formatter renders.
    # IMPORTANT: do NOT include ProcessorFormatter.wrap_for_formatter here --
    # that processor wraps event_dict in a (args, kwargs, event_dict) tuple
    # and is only valid as the LAST step of a structlog-native chain. Putting
    # it in foreign_pre_chain triggers `'tuple' object does not support item
    # deletion` in ProcessorFormatter.format() when stdlib logs (uvicorn,
    # etc.) flow through.
    shared_processors: list[Any] = [
        # ``merge_contextvars`` MUST be first so request_id (and any
        # other future contextvar) lands in the event dict before any
        # other processor inspects it.
        structlog.contextvars.merge_contextvars,
        add_request_id,
        add_process_id,
        add_log_source,
        redact_identity_text,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt='iso'),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        redact_error_text,
    ]

    # Configure structlog: shared processors, then the wrap_for_formatter
    # bridge that hands control back to stdlib logging's formatter.
    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure formatter for stdlib logging
    if json_logs:
        formatter = structlog.stdlib.ProcessorFormatter(
            processor=structlog.processors.JSONRenderer(),
            foreign_pre_chain=shared_processors,
        )
    else:
        formatter = structlog.stdlib.ProcessorFormatter(
            processor=structlog.dev.ConsoleRenderer(colors=True),
            foreign_pre_chain=shared_processors,
        )

    # Apply formatter to root logger
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(getattr(logging, log_level.upper()))
    # At DEBUG botocore logs each canonical request and its signature, which together are a
    # presigned URL (a bearer credential): its loggers never go below INFO.
    logging.getLogger('botocore').setLevel(max(logging.INFO, root_logger.level))

    access = logging.getLogger(ACCESS_LOGGER)
    if not any(isinstance(f, StripQueryString) for f in access.filters):
        access.addFilter(StripQueryString())
    if not any(isinstance(f, MaskSetupToken) for f in access.filters):
        access.addFilter(MaskSetupToken())


def configure_logging_from_settings() -> None:
    """:func:`configure_logging` with the deployment's ``json_logs`` and ``log_level`` settings: the one
    call every process that logs makes at start (a worker script's ``main``, a Celery worker's
    ``setup_logging`` signal)."""
    from src.config import get_settings

    settings = get_settings()
    configure_logging(json_logs=settings.json_logs, log_level=settings.log_level)


def get_logger(name: str) -> Any:
    """
    Get a structured logger instance.

    Args:
        name: Logger name (typically __name__)

    Returns:
        Structured logger with context binding support
    """
    return structlog.get_logger(name)
