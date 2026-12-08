"""The two tables of revision 0048 (chapter 17 INTERFACE section 4).

Each has ``project_id`` and the forced row-level-security policy of ``schema_0010``. Closed lists and bounds are read
from the model constants (``src/db/models/phone.py``), so a check and its model cannot differ. A hint goes with its
photo and a draft with its memory (``ON DELETE CASCADE``); both keep their row, device unnamed, when the phone that sent
them is forgotten (``ON DELETE SET NULL``).
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import PROJECT, Table, ck, closed_set, pk
from src.db.models.phone import DRAFT_STATES, HINT_KINDS, HINT_PAYLOAD_TEXT_BYTES
from src.schemas.curation.phone_titles import MAX_TITLE_DRAFT


_DEVICE = 'device_key bigint NULL -> phone_devices(device_key) SET NULL'

PHONE_HINTS = Table(
    'phone_hints',
    (
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
        'kind text NOT NULL',
        PROJECT,
        _DEVICE,
        'model text NOT NULL',
        'payload jsonb NOT NULL',
        'at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('photo_key', 'kind'),
        ck('kind', closed_set('kind', HINT_KINDS)),
        ck('payload', "jsonb_typeof(payload) = 'object'"),
        ck('payload_size', f'octet_length(payload::text) <= {HINT_PAYLOAD_TEXT_BYTES}'),
    ),
)

MEMORY_TITLE_DRAFTS = Table(
    'memory_title_drafts',
    (
        'memory_entity_key bigint NOT NULL -> entities(entity_key) CASCADE',
        PROJECT,
        _DEVICE,
        'draft text NOT NULL',
        'facts_revision bigint NOT NULL',
        'state text NOT NULL',
        'at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('memory_entity_key'),
        ck('draft', f'char_length(draft) BETWEEN 1 AND {MAX_TITLE_DRAFT}'),
        ck('state', closed_set('state', DRAFT_STATES)),
    ),
)

TABLES: tuple[Table, ...] = (PHONE_HINTS, MEMORY_TITLE_DRAFTS)

# Foreign keys that no key leads with (15a section 1, "Indexes"): the cascade of a deleted project, and the
# SET NULL of a forgotten phone, which finds the rows that name it (partial: most rows may name a device,
# but the index serves only the delete and the update of a device row).
FOREIGN_KEY_INDEXES: tuple[str, ...] = (
    'CREATE INDEX ix_phone_hints_project_id ON phone_hints (project_id)',
    'CREATE INDEX ix_phone_hints_device_key ON phone_hints (device_key) WHERE device_key IS NOT NULL',
    'CREATE INDEX ix_memory_title_drafts_project_id ON memory_title_drafts (project_id)',
    (
        'CREATE INDEX ix_memory_title_drafts_device_key ON memory_title_drafts (device_key) '
        'WHERE device_key IS NOT NULL'
    ),
)
