"""``photo_state.utility_by_metadata``: whether the file says a photo is a screen capture or a scan.

Revision ID: 0020a_utility_by_metadata
Revises: 0020_library_advanced

Memories keep utility photos out. The metadata half of that rule (software tag, default file name, a
PNG or WebP file or a phone-screen size with no camera) was tested at read time by a correlated
``NOT EXISTS`` over ``photos`` and ``photo_capture`` inside every created-output statement. For a
whole-library statement such as the memories' month counts the planner turned it into an anti join that
read every photo of the project and ran the regular expressions on each, on every read. The verdict
depends only on the file name, the size, the camera and the software, so it is stored: the
``photo_state`` writer (``store_photo_states``) sets it from ``src/domain/utility_metadata.py`` on every
photo insert, capture write and repoint, and the clause is the plain column test ``NOT
s.utility_by_metadata`` on a row the statement reads anyway. No index: the test filters rows the
statement already reached by ``ix_photo_state_taken`` or its primary key.

The column is ``NOT NULL DEFAULT false``: a constant default is a catalogue change only, PostgreSQL does not
rewrite the table (PostgreSQL 18, ALTER TABLE, "ADD COLUMN":
https://www.postgresql.org/docs/18/sql-altertable.html). The backfill is one set-based ``UPDATE ... FROM``
(https://www.postgresql.org/docs/18/sql-update.html) that sets ``true`` on the photos the rule marks, written
out below as v0.7.0 built it from the same patterns as the Python rule. The migration
role has ``BYPASSRLS`` (``src/db/roles.py``), so the project policies hide no row from it. A later change of
the rule's patterns needs its own revision with the same statement. Alembic ``op.add_column`` /
``op.execute`` (https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = '0020a_utility_by_metadata'
down_revision = '0020_library_advanced'
branch_labels = None
depends_on = None

# the rule as v0.7.0 built it (``metadata_utility_test('p', 'c')`` over the patterns of ``src/domain/utility_metadata.py``)
UTILITY_TEST = r"""(c.software ~* '(snagit|greenshot|sharex|lightshot|snipping tool|screenshot|screen capture|camscanner|adobe scan|office lens|genius scan|scansnap|naps2|tiny scanner)' OR substring(p.source_identifier from '[^/\\]+$') ~* '(screenshot|screen[ _-]?shot|screen[ _-]?capture|camscanner|(^|[^a-z])scan[ _-]?[0-9]|(^|[^a-z])scanned)' OR (COALESCE(c.camera_make, '') = '' AND COALESCE(c.camera_model, '') = '' AND (substring(p.source_identifier from '[^/\\]+$') ~* '\.(png|webp)$' OR (p.width, p.height) IN ((828, 1792), (1080, 2280), (1080, 2340), (1080, 2400), (1080, 2412), (1125, 2436), (1170, 2532), (1179, 2556), (1206, 2622), (1242, 2688), (1260, 2736), (1284, 2778), (1290, 2796), (1320, 2868), (1440, 3088), (1440, 3120), (1440, 3200), (1792, 828), (2280, 1080), (2340, 1080), (2400, 1080), (2412, 1080), (2436, 1125), (2532, 1170), (2556, 1179), (2622, 1206), (2688, 1242), (2736, 1260), (2778, 1284), (2796, 1290), (2868, 1320), (3088, 1440), (3120, 1440), (3200, 1440)))))"""

BACKFILL_SQL = (
    'UPDATE photo_state s SET utility_by_metadata = true '  # nosec B608  the patterns are constants
    'FROM photos p LEFT JOIN photo_capture c ON c.photo_key = p.photo_key '
    f'WHERE s.photo_key = p.photo_key AND {UTILITY_TEST}'
)


def upgrade() -> None:
    op.add_column(
        'photo_state',
        sa.Column(
            'utility_by_metadata', sa.Boolean(), server_default=sa.text('false'), nullable=False
        ),
    )
    op.execute(BACKFILL_SQL)


def downgrade() -> None:
    op.drop_column('photo_state', 'utility_by_metadata')
