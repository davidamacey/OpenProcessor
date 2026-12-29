"""The ``transcript:`` entries of an erased video: the file OpenTranscribe holds, deleted there last.

Kept apart from ``files.py`` because this step writes no file of the store; the transcript sweep imports it
to retry the entries, so the sweep needs no store mount.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.clients.opentranscribe import (
    DELETE_SCOPE,
    Purge,
    TranscribeDeleteRefusedError,
    TranscribeError,
    TranscribeHeldError,
)
from src.services.erasure.pending import clear_in


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from src.clients.opentranscribe import OpenTranscribeClient
    from src.db.repos.erasure import JobRow

logger = logging.getLogger(__name__)

TRANSCRIPT = 'transcript'


def transcript_entries_of(entries: Iterable[str]) -> list[str]:
    """The ``transcript:`` entries among ``entries``, in their order."""
    return [e for e in entries if e.startswith(f'{TRANSCRIPT}:')]


@dataclass(frozen=True)
class Removal:
    """What one try left: the row after it, and why its entries are still there."""

    row: JobRow
    accepted: int = 0
    """The files whose erasure OpenTranscribe has queued and not finished; their entries stay."""
    refused: str | None = None
    """The code of :class:`TranscribeDeleteRefusedError` when a deletion was refused."""


async def remove_transcripts(
    project_id: uuid.UUID, row: JobRow, client: OpenTranscribeClient
) -> Removal:
    """Ask OpenTranscribe to erase each ``transcript:`` file of the row (to its trash, then for good) and clear the
    entry of each one it no longer holds.

    An accepted erasure is only queued there, so its entry stays and the next try asks again: 404 is the one answer
    that says the file is gone. A file held back (a hold or a takedown review) or not this caller's to delete stays
    pending too. After an answer that is about the connection (not connected, a token without ``media:delete``,
    down) the rest is not asked for. The entries wait for the next try, and the local erasure is never failed by
    them."""
    accepted, refused = 0, None
    for entry in transcript_entries_of(row.pending_files):
        file_id = entry.partition(':')[2]
        try:
            await client.delete(file_id)
            if await client.purge(file_id) is Purge.ACCEPTED:
                accepted += 1
                continue
        except TranscribeHeldError:
            logger.warning('transcript_held_in_opentranscribe file=%s', file_id)
            continue
        except TranscribeDeleteRefusedError as refusal:
            logger.warning(
                'transcript_delete_refused_by_opentranscribe file=%s code=%s', file_id, refusal.code
            )
            refused = refusal.code
            if refused == DELETE_SCOPE:
                break
            continue
        except TranscribeError:
            break
        row = await clear_in(project_id, row, [entry], 0)
    return Removal(row, accepted, refused)
