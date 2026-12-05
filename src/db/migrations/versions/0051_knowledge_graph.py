"""The memories knowledge graph: typed relations between entities, the details of places, groups and holidays.

Revision ID: 0051_knowledge_graph
Revises: 0050_ingest_source_errors_index

``docs/design/photo_library/knowledge_graph_plan.md`` section 6. The same changes on a fresh database and on an
install at ``0050_ingest_source_errors_index``:

* the tables ``entity_relations`` (one typed edge between two entities, written by the graph build; a symmetric
  relation in both directions), ``place_details``, ``group_details`` and ``holiday_details`` (``schema_0051/tables.py``),
  each with ``project_id`` and the forced row-level-security policy of ``schema_0010``, and each row going with its
  entities (``ON DELETE CASCADE``);
* the closed lists ``entities.kind`` (``frequent_place``, ``social_group``, ``holiday``), ``analysers.kind``
  (``graph``) and ``memory_details.kind`` (``group``, ``last_seen``) grow (``schema_0051/changes.py``);
* ``event_details.away_evidence``: why an event counts as away (``located``, ``estimated``, ``timezone``);
* ``ix_photo_state_located_taken``, the partial index of located photos, built concurrently;
* ``op_relations_touching``, the definer function that reads the GIN index of ``entity_relations.support``
  for the bound project (array overlap is not leakproof under row-level security, so the application role
  cannot use that index through a plain qual; ``schema_0051/definer.py``).

The graph is derived data and is rebuilt by its job, so the revision fills nothing. Revisions 0020, 0026 and 0037 read
the model's lists of entity, memory and analyser kinds, so on a fresh database they already make the wider checks and
this revision makes them again, equal. The downgrade drops the tables, the
function, the column and the index, deletes the entities and memories of the new kinds and puts the old lists back
(an analyser row is immutable, so its old list returns ``NOT VALID``).

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD CONSTRAINT ... NOT VALID``, ``VALIDATE CONSTRAINT``,
https://www.postgresql.org/docs/18/sql-altertable.html), CREATE INDEX ("Building Indexes Concurrently", partial
indexes, https://www.postgresql.org/docs/18/sql-createindex.html), GIN built-in operator classes
(https://www.postgresql.org/docs/18/gin.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html), CREATE FUNCTION (``SECURITY DEFINER``, ``LEAKPROOF``,
https://www.postgresql.org/docs/18/sql-createfunction.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0051 import apply


revision = '0051_knowledge_graph'
down_revision = '0050_ingest_source_errors_index'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
