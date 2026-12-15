"""The frozen statement of revision 0100 (the revision file only calls :mod:`apply`).

``ix_calendar_events_described``: turning off "store descriptions" clears the description of every entry of the
library that has one (``library_calendar.clear_descriptions``). No index held those rows: ``ix_calendar_events_start``
leads with the project and holds every entry of it, so a library of 100,000 entries, a few hundred described, was read
in full. The partial index is by project and holds only the entries with a description. ``description IS NOT NULL``
is a null test, which is leakproof, so the forced row-level policy does not keep the index out of the plan.

The index is built without blocking writes (:mod:`src.db.migrations.concurrent`).
"""

from __future__ import annotations

from typing import Final


INDEX: Final = 'ix_calendar_events_described'
SQL: Final = (
    f'CREATE INDEX CONCURRENTLY {INDEX} ON calendar_events (project_id) '
    'WHERE description IS NOT NULL'
)
