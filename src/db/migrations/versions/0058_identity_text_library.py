"""Plate text for a library: three closed lists, the two-edit search keys of the text copies, the share switch.

Revision ID: 0058_identity_text_library
Revises: 0057_vector_key_cover

Lane c-p18b1 (the plate reading plan in ``docs/design/``, section 6, row L18-B1), one migration for the chapter:

* ``analysers.kind`` gains ``identity_text_boxes`` and ``identity_text_read``, ``box_texts.reader`` gains
  ``line_reader`` and ``region_text_runs.trigger`` gains ``library_pass`` (``schema_0058/changes.py``);
* ``txt.item_box_text.del_keys`` (the deletion neighbourhood of each fold token), the functions
  ``txt.deletion_keys`` and ``txt.near_folds`` and the writer ``txt.put_box_text`` that keeps the keys
  (``schema_0011/txt_search_v070.sql`` runs again), the chunked backfill of the keys of the rows already stored, and
  ``ix_item_box_text_del_keys`` built concurrently. The bootstrap installs ``fuzzystrmatch`` for
  ``levenshtein_less_equal`` (``src/db/roles.py``);
* ``include_plate_text`` on ``album_shares``, ``share_links`` and ``partner_shares``, default false: a share carries
  no plate text unless its owner turns the switch on (owner decision of 6 Dec).

``box_texts.raw_retention_days`` of the policy row is kept (owner question 7: enforced by lane L18-RET), so no
column goes. The downgrade drops the functions and columns, puts the first ``put_box_text`` back and returns the old
lists ``NOT VALID``.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD CONSTRAINT ... NOT VALID``, ``VALIDATE CONSTRAINT``,
``ADD COLUMN`` with a constant default, https://www.postgresql.org/docs/18/sql-altertable.html), CREATE INDEX
("Building Indexes Concurrently", https://www.postgresql.org/docs/18/sql-createindex.html), GIN built-in operator
classes and ``btree_gin`` (https://www.postgresql.org/docs/18/gin.html,
https://www.postgresql.org/docs/18/btree-gin.html), ``fuzzystrmatch`` (``levenshtein_less_equal``,
https://www.postgresql.org/docs/18/fuzzystrmatch.html), PL/pgSQL transaction management (``COMMIT`` in a ``DO``
block outside a transaction block, https://www.postgresql.org/docs/18/plpgsql-transactions.html), CREATE FUNCTION
(``SECURITY DEFINER``, ``IMMUTABLE``, https://www.postgresql.org/docs/18/sql-createfunction.html); Wolf Garbe,
SymSpell (the symmetric delete spelling correction algorithm).
"""

from __future__ import annotations

from src.db.migrations.schema_0058 import apply


revision = '0058_identity_text_library'
down_revision = '0057_vector_key_cover'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
