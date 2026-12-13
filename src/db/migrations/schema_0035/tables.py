"""The tables of revision 0035: print documents, the photos they hold and their output files.

Every table has ``project_id`` and the row-level-security policy of ``schema_0010``. A table is listed after the
tables it references. Closed lists are the ones frozen in ``values.py`` (the model constants as v0.7.0 had them).
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, closed_set, pk, uq
from src.db.migrations.schema_0035.values import (
    PRINT_KINDS,
    PRINT_OUTPUT_MEDIA,
    PRINT_OUTPUT_STATUSES,
    PRINT_SOURCE_KINDS,
    PRINT_STATES,
)


PRINT_DOCUMENTS = Table(
    'print_documents',
    (
        f'print_key bigint {IDENTITY}',
        PROJECT,
        'print_id uuid NOT NULL DEFAULT uuidv7()',
        'kind text NOT NULL',
        'title text NOT NULL',
        'source_kind text NOT NULL',
        'source_entity_key bigint NULL -> entities(entity_key) SET NULL',
        'source_body jsonb NOT NULL',
        'profile_id text NOT NULL',
        'page_size_id text NOT NULL',
        'options jsonb NOT NULL',
        'layout jsonb NOT NULL',
        'revision integer NOT NULL DEFAULT 0',
        'state text NOT NULL',
        'job_id uuid NULL -> jobs(id) SET NULL',
        'n_photos integer NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'updated_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('print_key'),
        uq('uq_print_documents_print_id', 'project_id', 'print_id'),
        ck('kind', closed_set('kind', PRINT_KINDS)),
        ck('source_kind', closed_set('source_kind', PRINT_SOURCE_KINDS)),
        ck('state', closed_set('state', PRINT_STATES)),
    ),
)

PRINT_MEMBERS = Table(
    'print_members',
    (
        'print_key bigint NOT NULL -> print_documents(print_key) CASCADE',
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
        PROJECT,
    ),
    (pk('print_key', 'photo_key'),),
)

PRINT_OUTPUTS = Table(
    'print_outputs',
    (
        f'output_key bigint {IDENTITY}',
        PROJECT,
        'output_id uuid NOT NULL DEFAULT uuidv7()',
        'print_key bigint NOT NULL -> print_documents(print_key) CASCADE',
        'layout_revision integer NOT NULL',
        'media text NOT NULL',
        'status text NOT NULL',
        'job_id uuid NULL',
        'output_key_store text NULL',
        'size_bytes bigint NULL',
        'page_count integer NULL',
        'report jsonb NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'file_deleted_at timestamptz NULL',
    ),
    (
        pk('output_key'),
        uq('uq_print_outputs_output_id', 'project_id', 'output_id'),
        ck('media', closed_set('media', PRINT_OUTPUT_MEDIA)),
        ck('status', closed_set('status', PRINT_OUTPUT_STATUSES)),
    ),
)

TABLES = (PRINT_DOCUMENTS, PRINT_MEMBERS, PRINT_OUTPUTS)
