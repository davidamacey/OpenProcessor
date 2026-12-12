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
"""Claims that ended with no outcome (a worker that died) before a row is given up as ``processing_failed``."""
MAX_ERROR_MESSAGE: Final = 500
"""The longest sentence a row keeps of why it waits or failed."""
PROCESSING_FAILED_WORDS: Final = 'The server could not process this file. It is safe on the server and will be tried again when it is sent again.'
"""The sentence of a row that ran out of claims (``processing_failed``), served in verify and on the Phones page."""
