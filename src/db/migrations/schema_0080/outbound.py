"""``outbound_copies``: the burned copies of what leaves the account (plan 15 section 4.10).

The key of a copy is the item, the privacy-setting revision, the styles, the box revision (``box_digest``) and the
recipe, so a change of either revision makes a new key and an old copy is never served again. The closed lists are
written out here and never imported from the live code.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, closed_set, pk, uq


COPY_PARTS: Final = ('pictures', 'video')
COPY_STATES: Final = ('pending', 'ready', 'failed')
COPY_METHODS: Final = ('picture', 'copy', 'segments', 'full')
BURN_FALLBACKS: Final = (
    'codec_not_h264',
    'profile_unsupported',
    'interlaced',
    'variable_frame_rate',
    'rotated',
    'edit_list',
    'parameter_change',
    'open_gop',
    'dirty_majority',
    'join_check_failed',
)
COPY_STYLES: Final = tuple(
    f'face={face};plate={plate}'
    for face in ('show', 'blur', 'hide')
    for plate in ('show', 'blur', 'hide')
)

OUTBOUND_COPIES: Final = Table(
    'outbound_copies',
    (
        f'copy_key bigint {IDENTITY}',
        'copy_id uuid NOT NULL DEFAULT uuidv7()',
        PROJECT,
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
        'part text NOT NULL',
        'privacy_revision bigint NOT NULL',
        'styles text NOT NULL',
        'box_digest text NOT NULL',
        'recipe smallint NOT NULL',
        'ledger_stamp text NULL',
        "state text NOT NULL DEFAULT 'pending'",
        'reason text NULL',
        'method text NULL',
        'fallback text NULL',
        'bytes bigint NULL',
        'job_id uuid NULL',
        'made_at timestamptz NULL',
        'used_at timestamptz NOT NULL DEFAULT now()',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('copy_key'),
        uq('uq_outbound_copies_copy_id', 'copy_id'),
        uq(
            'uq_outbound_copies_key',
            'project_id',
            'photo_key',
            'part',
            'privacy_revision',
            'styles',
            'box_digest',
            'recipe',
        ),
        ck('part', closed_set('part', COPY_PARTS)),
        ck('state', closed_set('state', COPY_STATES)),
        ck('method', f'method IS NULL OR {closed_set("method", COPY_METHODS)}'),
        ck(
            'fallback',
            f"fallback IS NULL OR (method = 'full' AND {closed_set('fallback', BURN_FALLBACKS)})",
        ),
        ck('styles', closed_set('styles', COPY_STYLES)),
        ck('box_digest', "box_digest ~ '^[0-9a-f]{64}$'"),
        ck('ledger_stamp', "(part = 'video') = (ledger_stamp IS NOT NULL)"),
        ck('reason', "(state = 'failed') = (reason IS NOT NULL)"),
    ),
)
INDEXES: Final = (
    (
        'CREATE INDEX IF NOT EXISTS ix_outbound_copies_revision ON outbound_copies '
        '(project_id, privacy_revision, copy_key)'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_outbound_copies_used ON outbound_copies '
        '(project_id, used_at, copy_key)'
    ),
    'CREATE INDEX IF NOT EXISTS ix_outbound_copies_photo_key ON outbound_copies (photo_key)',
)
