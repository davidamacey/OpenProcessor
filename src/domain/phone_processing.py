"""What a phone upload is while the server works on it: the roles of an upload, the states of its row and the limits
that row keeps (plan ``docs/design/phone_async_ingest_plan.md`` sections 3 and 5).

A phone's upload is accepted at once (its bytes are kept and a row in ``phone_uploads`` says so) and analysed later by
the ``phone_upload_process`` job. The row is deleted when the photo is stored, so a row that exists is an upload
the server has kept and not finished: ``queued`` (due to be claimed), ``waiting`` (a member whose original is not
stored yet), ``processing`` (claimed by a drain) or ``failed`` (kept for the verify answer and the Phones page).
"""

from __future__ import annotations

from typing import Final


UPLOAD_ROLES: Final = ('original', 'edited', 'recipe', 'motion')
"""The parts of a photo a phone sends: the file itself, its edited render, its edit recipe, its Live clip."""
UPLOAD_STATES: Final = ('queued', 'waiting', 'processing', 'failed')
MAX_CRASHES: Final = 3
"""Claims that ended with no outcome (a worker that died) before a row is given up as ``processing_failed``: the first
may be a neighbour's fault, the later ones run the row alone."""
DRAIN_TICK_S: Final = 60
"""The period of the tick that starts a library's drain when the hook's own start missed it, and the idempotency slot of its start."""
RECHECK_MOVING_S: Final = 10
"""What verify tells a phone to wait before asking again while its uploads are being processed."""
RECHECK_HELD_S: Final = 60
"""The same while one of them is held up (the engine is down, the database busy): it moves when that clears."""
MAX_ERROR_MESSAGE: Final = 500
"""The longest sentence a row keeps of why it waits or failed."""
PROCESSING_FAILED_WORDS: Final = 'The server could not process this file. It is safe on the server, which tries it again every day.'
"""The sentence of a row that ran out of claims (``processing_failed``), served in verify and on the Phones page."""
PROCESSING_FAILED: Final = 'processing_failed'
"""The code a row fails with when its claims end with no outcome :data:`MAX_CRASHES` times."""

# The codes a row stores when it fails (``last_error_code``); the ones that are also a refusal code of the upload
# routes (``ErrorCode``) carry its name.
FORMAT_UNDETECTED: Final = 'format_undetected'
PHOTO_TOO_LARGE: Final = 'photo_too_large'
QUOTA_EXCEEDED: Final = 'quota_exceeded'
ORIGINAL_NOT_STORED: Final = 'upload_original_not_stored'
ORIGINAL_UNKNOWN: Final = 'upload_original_unknown'

ORIGINAL_NOT_STORED_WORDS: Final = (
    'This part belongs to a photo the server could not store, so it was not kept.'
)
"""The sentence of a member whose original failed."""
BUSY_NOTE: Final = (
    'The server is busy with other work. Your photos are safe and will be processed shortly.'
)
ENGINE_SLOW_NOTE: Final = "The server's photo engine is taking longer than usual. Your photos are safe and will be processed shortly."
"""The engine was reached and did not answer in time (busy with other photos): it is running."""
ENGINE_STARTING_NOTE: Final = "The server's photo engine is still starting. Your photos are safe and will be processed when it is ready."
"""The engine's models were still loading when the job's wait for them ended."""
TRANSIENT_NOTES: Final = {
    'engine_unavailable': (
        "The server's photo engine is not running. Your photos are safe and will be processed when it is back."
    ),
    'database_busy': "The server's database is busy. Your photos are safe and will be processed in a moment.",
    'busy': BUSY_NOTE,
    'changed_meanwhile': BUSY_NOTE,
}
"""The note a held-up row carries, by the kind of the failure that held it (the ingest's transient kinds): it says
the photos are safe and when they are processed, never an error the person can do anything about."""
