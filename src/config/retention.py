"""How long rows live before the reaper deletes them (02a section 9).

Constants, not environment, until a deployment needs to tune one. Each lane that owns a table
adds its own line here and its delete to the reaper's retention rule.
"""

from __future__ import annotations

from datetime import timedelta


EVENTS_MAX_AGE = timedelta(hours=24)
TERMINAL_JOBS_MAX_AGE = timedelta(days=90)
WORKER_CAPABILITIES_MAX_AGE = timedelta(days=1)
GPU_DEVICES_MAX_AGE = timedelta(days=1)
METADATA_REPORT_MAX_AGE = timedelta(minutes=10)
SHORT_RESULT_MAX_AGE = timedelta(hours=1)
SHORT_RESULT_KINDS = ('library_lookup', 'library_search_ask')
"""Job kinds whose ``result`` holds text a person was shown once (a model's answer about a photo, the chips
of a question with names of the library). The reaper clears the result of a terminal job of these kinds after
:data:`SHORT_RESULT_MAX_AGE`; the row itself follows :data:`TERMINAL_JOBS_MAX_AGE`. A kind that stores such a
result adds its name here."""
DELETE_BATCH = 10_000
TRASH_RETENTION_DAYS = 30
"""Days a trashed photo stays in the trash before the daily expiry erases it (until the owner asks
for a per-library setting)."""
