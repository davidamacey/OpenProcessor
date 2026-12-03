"""``geo_places.parent_geonames_id``: the town a district belongs to.

Revision ID: 0043_place_parents
Revises: 0042_video_sweeps

GeoNames lists the districts of a city as populated places of their own (Paris's arrondissements are ``PPL``,
Marseille's ``PPLA5``), so the nearest row of a photo in a city is a district and the city itself was never held.
The loader (``src/services/library/places_load.py``) now names, for each row, the seat of the municipality it lies in
(the row of the same ``admin4`` unit with the highest feature code), and the place job places a photo at that town.
The district row stays in the table as a position to measure from, so a photo in the 16th is still nearer Passy
than a suburb's centre.

A nullable column added with no default is stored as a null in the table's metadata, so ``ADD COLUMN`` does not
rewrite the table (PostgreSQL 18, ALTER TABLE, https://www.postgresql.org/docs/18/sql-altertable.html); Alembic
``op.add_column`` (https://alembic.sqlalchemy.org/en/latest/ops.html#alembic.operations.Operations.add_column). No
index and no foreign key: the place job reads the parent through the primary key of ``geo_places``, and the loader
replaces the rows of a data set chunk by chunk, so a foreign key would refuse the order of its own upserts.
Rows loaded before this revision have a null parent until ``places install --force`` loads the data again.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = '0043_place_parents'
down_revision = '0042_video_sweeps'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('geo_places', sa.Column('parent_geonames_id', sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column('geo_places', 'parent_geonames_id')
