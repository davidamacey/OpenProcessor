"""Class former names: the names a rename took from a class, so its labels follow it.

Revision ID: 0112_class_former_names
Revises: 0111_person_successor

A label refers to its class by name. ``project_class_former_names`` keeps the names a rename replaced, and
``deployment_settings`` accepts ``class_rename_repair``, the mark of the upgrade's repair of renames made before this
revision. Expand only: nothing stored changes.

Downgrade: the former names are lost, so a label of a renamed class is unresolved again at its next fold, and a holdout
freeze that recorded its class id (``class_id_hint``) can no longer be read by the older code, which refuses a field it
does not know.
"""

from __future__ import annotations

from src.db.migrations.schema_0112 import apply


revision = '0112_class_former_names'
down_revision = '0111_person_successor'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
