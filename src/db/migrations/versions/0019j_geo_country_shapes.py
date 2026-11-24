"""The country outlines a position far from any town is placed in.

Revision ID: 0019j_geo_country_shapes
Revises: 0019i_item_read_indexes

Lane FX-PLC (chapter 4 gate, row 6). The place job names a photo by its nearest GeoNames town within
100 km, so a photo taken in Antarctica, Greenland or the outback got no place at all, where Apple
Photos files it under its country. ``geo_country_shapes`` holds GeoNames' own country boundaries
(``shapes_all_low``, CC BY 4.0) so the job can name the country of such a position, and no town.

One row per ring of a GeoJSON polygon: ``part`` numbers the polygons of a country (a ``MultiPolygon``
has many), ``ring`` is 0 for the outer boundary and 1, 2, ... for its holes (a lake, an enclave). The
outline is the built-in ``polygon`` type, so ``polygon @> point`` answers "is the position inside" with
no extension (PostGIS is not in the Postgres image). ``ix_geo_country_shapes_box`` is a GiST index on the
outline's bounding box (``box_ops``: ``box @> box``), which finds the few candidate rings of a position
before the exact test; the primary key ``(country_geonames_id, part, ring)`` finds the holes of a part.
Shared reference data like ``geo_places``: no project, no row-level security, written only by the place
loader.

Official documentation read: PostgreSQL 18 geometric types and the geometric functions and operators
(https://www.postgresql.org/docs/18/datatype-geometric.html, functions-geometry.html: ``@>`` for
``polygon, point`` and ``box, box``; ``box(polygon)``), and GiST built-in operator classes
(https://www.postgresql.org/docs/18/gist.html#GIST-BUILTIN-OPCLASSES: ``box_ops`` supports ``@>``).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010.ddl import Table, pk


revision = '0019j_geo_country_shapes'
down_revision = '0019i_item_read_indexes'
branch_labels = None
depends_on = None

GEO_COUNTRY_SHAPES = Table(
    'geo_country_shapes',
    (
        'country_geonames_id integer NOT NULL',
        'country_code char(2) NOT NULL',
        'part integer NOT NULL',
        'ring integer NOT NULL',
        'outline polygon NOT NULL',
        'dataset_version text NOT NULL',
    ),
    (pk('country_geonames_id', 'part', 'ring'),),
)


def upgrade() -> None:
    op.execute(GEO_COUNTRY_SHAPES.create_sql())
    op.execute(
        'CREATE INDEX ix_geo_country_shapes_box ON geo_country_shapes USING gist (box(outline))'
    )


def downgrade() -> None:
    op.execute('DROP TABLE geo_country_shapes')
