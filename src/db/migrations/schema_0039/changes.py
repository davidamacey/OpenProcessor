"""What revision 0039 changes in a table that exists: the closed list of ``library_import_items.source_kind``.

The new list is read from the model constant (``IMPORT_SOURCE_KINDS``, ``phone`` appended); the old one is
what ``0034_library_backup`` left (``IMPORT_SOURCE_KINDS_0034``), restored ``NOT VALID`` by the downgrade so an
imported phone item is not deleted (PostgreSQL 18, ALTER TABLE, ``ADD CONSTRAINT ... NOT VALID``).
"""

from __future__ import annotations

from src.db.migrations.schema_0020.changes import swap_check
from src.db.migrations.schema_0034.changes import IMPORT_SOURCE_KINDS_0034
from src.db.migrations.schema_0039.values import IMPORT_SOURCE_KINDS


_IMPORT_KIND = ('library_import_items', 'source_kind', 'source_kind')


def widen_statements() -> tuple[str, ...]:
    return swap_check(*_IMPORT_KIND, IMPORT_SOURCE_KINDS)


def narrow_statements() -> tuple[str, ...]:
    return swap_check(*_IMPORT_KIND, IMPORT_SOURCE_KINDS_0034, ' NOT VALID')
