"""The table of revision 0047: the colours a photo clearly shows, each with its strength.

It has ``project_id`` and the row-level-security policy of ``schema_0010`` and goes with its photo
(``ON DELETE CASCADE``). The primary key leads with ``photo_key`` so the cascade of a deleted photo finds its rows;
the index of the filter and of the ranked list is ``ix_photo_colours_strength`` (``changes.py``). The palette has
eleven colours, indexes 0 to 10, frozen here (a released revision never reads a constant that may change).
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import PROJECT, Table, ck, pk


PHOTO_COLOURS = Table(
    'photo_colours',
    (
        PROJECT,
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
        'colour smallint NOT NULL',
        'strength real NOT NULL',
    ),
    (
        pk('photo_key', 'colour'),
        ck('colour', 'colour BETWEEN 0 AND 10'),
        ck('strength', 'strength > 0 AND strength <= 1'),
    ),
)

TABLES: tuple[Table, ...] = (PHOTO_COLOURS,)
