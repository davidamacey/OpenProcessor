"""The tables of revision 0026: birth dates, the surfacing log, photo views and calendar album overrides.

Every table has ``project_id`` and the row-level-security policy of ``schema_0010``. A table is listed
after the tables it references. Closed lists are the ones frozen in ``values.py`` (the models' lists as v0.7.0 had them), except the
override decisions, which 0027 widened (frozen here as 0026 made them).
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import PROJECT, Table, ck, closed_set, pk
from src.db.migrations.schema_0026.values import BIRTH_YEAR_MAX, BIRTH_YEAR_MIN, SURFACE_REASONS


OVERRIDE_DECISIONS_0026 = ('added', 'removed')
"""The closed list of an override's decision as 0026 made it; 0027 adds ``pinned``."""

_ENTITY = 'bigint NOT NULL -> entities(entity_key) CASCADE'
_PHOTO = 'bigint NOT NULL -> photos(photo_key) CASCADE'

MEMORY_SURFACED = Table(
    'memory_surfaced',
    (
        PROJECT,
        'surfaced_on date NOT NULL',
        f'entity_key {_ENTITY}',
        'slot smallint NOT NULL',
        'reason text NOT NULL',
        'years smallint NULL',
        'opened_at timestamptz NULL',
    ),
    (
        pk('project_id', 'surfaced_on', 'entity_key'),
        ck('reason', closed_set('reason', SURFACE_REASONS)),
    ),
)

PHOTO_EXPOSURE = Table(
    'photo_exposure',
    (
        f'photo_key {_PHOTO}',
        PROJECT,
        'last_shown_at timestamptz NULL',
        'shown_count integer NOT NULL DEFAULT 0',
        'last_opened_at timestamptz NULL',
        'opened_count integer NOT NULL DEFAULT 0',
    ),
    (pk('photo_key'),),
)

PERSON_DETAILS = Table(
    'person_details',
    (
        f'entity_key {_ENTITY}',
        PROJECT,
        'birth_month smallint NULL',
        'birth_day smallint NULL',
        'birth_year smallint NULL',
    ),
    (
        pk('entity_key'),
        ck('birth_month', 'birth_month IS NULL OR birth_month BETWEEN 1 AND 12'),
        ck('birth_day', 'birth_day IS NULL OR birth_day BETWEEN 1 AND 31'),
        ck('birth_month_day', '(birth_month IS NULL) = (birth_day IS NULL)'),
        ck(
            'birth_year',
            f'birth_year IS NULL OR birth_year BETWEEN {BIRTH_YEAR_MIN} AND {BIRTH_YEAR_MAX}',
        ),
    ),
)

SMART_ALBUM_OVERRIDES = Table(
    'smart_album_overrides',
    (
        'smart_album_key bigint NOT NULL -> smart_albums(smart_album_key) CASCADE',
        f'photo_key {_PHOTO}',
        PROJECT,
        'decision text NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('smart_album_key', 'photo_key'),
        ck('decision', closed_set('decision', OVERRIDE_DECISIONS_0026)),
    ),
)

TABLES: tuple[Table, ...] = (
    MEMORY_SURFACED,
    PHOTO_EXPOSURE,
    PERSON_DETAILS,
    SMART_ALBUM_OVERRIDES,
)
