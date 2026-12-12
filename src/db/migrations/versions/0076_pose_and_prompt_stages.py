"""Pose and prompts are stages of the photo choice: the key-point column, the two stored keys, ``run_on_ingest`` retired.

Revision ID: 0076_pose_and_prompt_stages
Revises: 0075_video_processing

Plan 13 card VC5 (``docs/design/v080_rust/13_video_stage_choice_plan.md`` sections 4.6, 4.7 and 4.13).
``detections.keypoints`` (``real[]``, flat ``x, y, visibility`` triples, a check that the length is a multiple of three)
holds the key points of a pose item. Every stored ``processing`` document gains ``pose`` (off) and ``open_vocab``: a
project whose active open-vocabulary set said ``run_on_ingest`` gets ``open_vocab`` on (and, with no stored choice, the
whole ``full`` document beside it), so what ran on its new photos keeps running. The key ``run_on_ingest`` then leaves
every stored body of an open-vocabulary set by the method of ``0069_retire_detector_output`` (the trigger off, the body
rewritten in Python, ``body_sha256`` recomputed with ``src.db.repos.config_base.body_sha256``): the active set revisions
therefore get a new hash, and the digest is stored nowhere but on the revision row.

The settings move is one ``UPDATE`` over ``project_settings`` (one row per project), the set bodies are few, and the
column is added without a rewrite, so there is nothing to batch by key range. The check is added ``NOT VALID`` under
``lock_timeout`` and validated in an autocommit block after that DDL committed, so the scan holds no
``ACCESS EXCLUSIVE``. Every step is idempotent. No closed list
changes: the pose analyser is of the kind ``detector`` and the ledger kinds have no check.

The downgrade first restores ``run_on_ingest`` on the set bodies from ``processing.stages.open_vocab`` (``true`` on the
active revision of the set of each project whose choice has it on, ``false`` on every other body, the hash recomputed
the same way), then removes the two keys, then drops the check and the column.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, ``ADD CONSTRAINT ... NOT VALID``, ``VALIDATE
CONSTRAINT``, ``DISABLE TRIGGER``; https://www.postgresql.org/docs/18/sql-altertable.html), JSON functions and operators
(``jsonb_set``, ``||``, ``-``, ``@>``, ``?``; https://www.postgresql.org/docs/18/functions-json.html); Alembic "Operation
Reference" (``op.execute``, ``op.get_bind``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0076 import apply


revision = '0076_pose_and_prompt_stages'
down_revision = '0075_video_processing'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
