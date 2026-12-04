"""``geo_place_aliases``: the other names a first-level region is typed by ("Algarve" for the Faro district).

Revision ID: 0044_place_aliases
Revises: 0043_place_parents

GeoNames names a first-level region by one name (``admin1CodesASCII.txt``), and people type the name they know:
the region of ``PT.09`` is the Faro district in GeoNames and the Algarve to everyone. The places loader
(``src/services/library/places_load.py``) now reads the region's alternate names from GeoNames'
``alternateNamesV2`` (https://download.geonames.org/export/dump/readme.txt: historic names and the pseudo-languages
``abbr``, ``link``, ``wkdt`` and the like left out) and a small curated file for the names GeoNames does not list,
and stores them here. The understanding's place read looks a typed name up in this table's key and joins the
region the library holds.

Deployment-wide reference data like ``geo_places`` (no project, no row security). The primary key leads with
``key_name``, the name folded by the parser's own rule (``src/db/text_fold.py``, in SQL: the loader builds the key
with it), so the lookup by the typed name is the key's own probe and needs no index of its own; a second index would
only copy it. No foreign key to ``geo_places``: the loader replaces the table whole in one transaction and the
regions are not rows of any table. A new table, so no existing row is rewritten; ``places install --force`` fills it.

Official documentation read: PostgreSQL 18 CREATE TABLE and 11.1 Index Types
(https://www.postgresql.org/docs/18/sql-createtable.html, https://www.postgresql.org/docs/18/indexes-types.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010.ddl import Table, pk


revision = '0044_place_aliases'
down_revision = '0043_place_parents'
branch_labels = None
depends_on = None

GEO_PLACE_ALIASES = Table(
    'geo_place_aliases',
    (
        'key_name text NOT NULL',
        'country_code char(2) NOT NULL',
        'admin1_code text NOT NULL',
        'name text NOT NULL',
        'source text NOT NULL',
    ),
    (pk('key_name', 'country_code', 'admin1_code'),),
)


def upgrade() -> None:
    op.execute(GEO_PLACE_ALIASES.create_sql())


def downgrade() -> None:
    op.execute('DROP TABLE geo_place_aliases')
