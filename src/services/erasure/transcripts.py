"""The ``transcript:`` entries of an erased video: the file OpenTranscribe holds, deleted there last.

Kept apart from ``files.py`` because this step writes no file of the store; the transcript sweep imports it
to retry the entries, so the sweep needs no store mount.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.clients.opentranscribe import TranscribeError, TranscribeHeldError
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


async def remove_transcripts(
    project_id: uuid.UUID, row: JobRow, client: OpenTranscribeClient
) -> JobRow:
    """Delete each ``transcript:`` file of the row in OpenTranscribe (to its trash, then for good) and clear its
    entry. A file the server no longer holds counts as deleted; a file it holds back (a hold or a takedown review)
    stays pending, and so does everything after an answer that is no answer (not connected, refused, down): the
    entries wait for the next try, and the local erasure is never failed by them."""
    for entry in transcript_entries_of(row.pending_files):
        file_id = entry.partition(':')[2]
        try:
            await client.delete(file_id)
            await client.purge(file_id)
        except TranscribeHeldError:
            logger.warning('transcript_held_in_opentranscribe file=%s', file_id)
            continue
        except TranscribeError:
            break
        row = await clear_in(project_id, row, [entry], 0)
    return row
