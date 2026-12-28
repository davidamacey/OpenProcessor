"""What becomes of one claimed upload: stored, held up, or refused (plan ``docs/design/phone_async_ingest_plan.md``
section 6.3).

:class:`Outcome` is the row's fate in the form the drain's close writes: ``stored`` (the photo is in the library: the
row is deleted and the members that wait for it are released), ``defer`` (the file is not at fault, a transient
failure: the row waits ``pause_s`` seconds and no attempt is spent) or ``fail`` (the row is kept with a code and a
sentence, which verify and the Phones page serve). :func:`of_result` reads an ingest result, so the mapping from the
ingest's error kinds is in one place, with the sentences of ``src/domain/phone_processing.py`` and ``phone_words``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from src.config import frame_engine
from src.config.engine_client import REFUSED_MESSAGE
from src.domain import phone_processing, phone_words
from src.services.curation.bulk_ingest.source_queue import retry_pause_s
from src.services.curation.ingest_models import ERROR_KIND_QUOTA_EXCEEDED, ERROR_KIND_TOO_LARGE
from src.services.curation.uploaded_ingest import ERROR_KIND_KEEP_FAILED


if TYPE_CHECKING:
    from src.db.repos.phone_uploads import UploadRow
    from src.services.curation.ingest_models import IngestResult

ENGINE_UNAVAILABLE: Final = 'engine_unavailable'
BUSY: Final = 'busy'
DATABASE_BUSY: Final = 'database_busy'


@dataclass(frozen=True)
class Outcome:
    """The fate of the row ``upload_key``."""

    upload_key: int
    kind: Literal['stored', 'defer', 'fail']
    code: str | None = None
    message: str | None = None
    pause_s: float = 0.0


def stored(row: UploadRow) -> Outcome:
    return Outcome(row.upload_key, 'stored')


def failed(row: UploadRow, code: str, message: str) -> Outcome:
    return Outcome(row.upload_key, 'fail', code, message)


def deferred(row: UploadRow, error_kind: str, note: str | None = None) -> Outcome:
    """Held up by ``error_kind`` (one of the ingest's transient kinds): it waits that kind's pause with ``note``, or
    with the kind's own."""
    pause = retry_pause_s(error_kind)
    if pause is None:
        msg = f'{error_kind!r} is not a transient kind'
        raise ValueError(msg)
    note = note or phone_processing.TRANSIENT_NOTES.get(error_kind, phone_processing.BUSY_NOTE)
    return Outcome(row.upload_key, 'defer', error_kind, note, pause)


def engine_held(row: UploadRow, stage_timeout: str | None) -> Outcome:
    """Held up by the engine. One that did not answer within the call's budget (``stage_timeout``) is running and slow;
    only one that could not be reached is called not running."""
    return deferred(
        row, ENGINE_UNAVAILABLE, phone_processing.ENGINE_SLOW_NOTE if stage_timeout else None
    )


def sign_in_refused(row: UploadRow) -> Outcome:
    """Held up by an engine that refuses this server: the file is not at fault and no attempt is spent; its
    note says what a person has to put right."""
    return deferred(row, ENGINE_UNAVAILABLE, REFUSED_MESSAGE)


def stopped(row: UploadRow) -> Outcome:
    """Given back with no note and due at once: the drain was cancelled or paused, the file is not at fault."""
    return Outcome(row.upload_key, 'defer', None, None, 0.0)


def of_result(row: UploadRow, result: IngestResult) -> Outcome:
    """The row's fate from the ingest's result for its photo.

    A stored photo and one the library already held are both done. A failure that says nothing about the file (the
    engine or the database could not take it now, the store could not keep it, another run wrote it meanwhile) is
    held up. A photo above the engine's limits, an owner out of room and a file that does not read as what it is each
    get their own code and sentence; anything else is a file that will not read on another try.
    """
    if result.status != 'failed':
        return stored(row)
    kind = result.error_kind or ''
    if kind == ERROR_KIND_KEEP_FAILED:
        return deferred(row, BUSY)
    if kind == ENGINE_UNAVAILABLE:
        return engine_held(row, result.stage_timeout)
    if retry_pause_s(kind) is not None:
        return deferred(row, kind)
    if kind == ERROR_KIND_TOO_LARGE:
        return failed(
            row,
            phone_processing.PHOTO_TOO_LARGE,
            phone_words.photo_too_large_words(frame_engine.max_message_mib()),
        )
    if kind == ERROR_KIND_QUOTA_EXCEEDED:
        return failed(
            row, phone_processing.QUOTA_EXCEEDED, phone_words.REFUSAL_WORDS['quota_exceeded']
        )
    words = (
        phone_words.UPLOAD_UNREADABLE_VIDEO_WORDS
        if row.extension
        else phone_words.UPLOAD_UNREADABLE_WORDS
    )
    return failed(row, phone_processing.FORMAT_UNDETECTED, words)
