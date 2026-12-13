"""Values of ``src.db.models.library_prints`` as v0.7.0 shipped them, frozen for this package.

A released revision never reads a value from live application code: a later release may widen a list or change a
pattern, and a fresh install must still build what v0.7.0 built (Alembic, Operations.execute: "it's a recommended
practice to at least ensure the definition of a table is self-contained within the migration script"). The values
are the ones of the v0.7.0 tag; ``tests/storage/test_released_revisions_self_contained.py`` keeps live code out.
"""

from __future__ import annotations

from typing import Final


PRINT_KINDS: Final = ('book', 'calendar', 'prints', 'collage', 'contact_sheet')

PRINT_OUTPUT_MEDIA: Final = ('pdf', 'zip')

PRINT_OUTPUT_STATUSES: Final = ('queued', 'running', 'done', 'failed')

PRINT_SOURCE_KINDS: Final = ('memory', 'album', 'range', 'selection')

PRINT_STATES: Final = ('laying_out', 'draft', 'failed')
