"""What revision 0048 changes in tables that exist: ``photo_capture.hdr_kind`` and the checkpoint kinds.

``ADD COLUMN`` without a default changes only the catalogue (PostgreSQL 18 ALTER TABLE,
https://www.postgresql.org/docs/18/sql-altertable.html); the check on the new column holds for the ``NULL`` of every
row, and ``NULL`` means "not read yet": the capture re-read (``PARSER_VERSION`` moves in the HDR lane) fills the
column. ``phone_sync_checkpoints.kind`` is widened to the two feeds of shared albums (kinds 4 and 5, chapter 17
INTERFACE section 8): a device's position in a feed is stored like any other, while a mark never has those kinds
(``phone_sync_marks`` keeps its check). The downgrade restores the old list ``NOT VALID``, so a checkpoint of the
dropped kinds is not deleted by it.

``audit_events.kind`` gains ``device_connected`` (``access.AUDIT_KINDS``, which also feeds the label list), the audit
word of a phone connecting; revision 0039 widened it by ``device_forgotten`` only. Nothing writes the row here. The
downgrade restores the list without it ``NOT VALID``, so a row of that kind is not deleted.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import closed_set
from src.db.migrations.schema_0020.changes import swap_check
from src.db.migrations.schema_0036 import access
from src.db.migrations.schema_0048.values import CHECKPOINT_KINDS, HDR_KINDS, MARK_KINDS


_CHECKPOINT_CHECK = 'ck_phone_sync_checkpoints_kind'
_AUDIT = ('audit_events', 'kind', 'kind')
PREVIOUS_AUDIT_KINDS = tuple(k for k in access.AUDIT_KINDS if k != 'device_connected')


def _kinds(kinds: tuple[int, ...]) -> str:
    return f'kind IN ({", ".join(str(k) for k in kinds)})'


UP: tuple[str, ...] = (
    'ALTER TABLE photo_capture ADD COLUMN hdr_kind text NULL',
    (
        'ALTER TABLE photo_capture ADD CONSTRAINT ck_photo_capture_hdr_kind '
        f'CHECK (hdr_kind IS NULL OR {closed_set("hdr_kind", HDR_KINDS)})'
    ),
    f'ALTER TABLE phone_sync_checkpoints DROP CONSTRAINT {_CHECKPOINT_CHECK}',
    (
        f'ALTER TABLE phone_sync_checkpoints ADD CONSTRAINT {_CHECKPOINT_CHECK} '
        f'CHECK ({_kinds(CHECKPOINT_KINDS)})'
    ),
    *swap_check(*_AUDIT, access.AUDIT_KINDS),
)

DOWN: tuple[str, ...] = (
    f'ALTER TABLE phone_sync_checkpoints DROP CONSTRAINT {_CHECKPOINT_CHECK}',
    (
        f'ALTER TABLE phone_sync_checkpoints ADD CONSTRAINT {_CHECKPOINT_CHECK} '
        f'CHECK ({_kinds(MARK_KINDS)}) NOT VALID'
    ),
    *swap_check(*_AUDIT, PREVIOUS_AUDIT_KINDS, ' NOT VALID'),
    'ALTER TABLE photo_capture DROP COLUMN hdr_kind',
)
