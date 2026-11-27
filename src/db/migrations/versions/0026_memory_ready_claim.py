"""The claim kind ``memory_ready_set``: a person's "Finish now" on a memory is a claim.

Revision ID: 0026_memory_ready_claim
Revises: 0024_memories_calendar

``POST {L}/memories/{memory_id}/ready`` writes ``memory_details.ready_at`` and, in the same transaction, a
``memory_ready_set`` claim on the memory, so the catalogue's clean-up (which keeps every memory with a claim)
never removes a memory the person finished by hand. The generator's own ``ready_at`` writes no claim.
The row of ``claim_kinds`` comes from the domain catalogue (``seed_claim_kinds``, ``ON CONFLICT DO
NOTHING``); the downgrade removes it. No table or column changes.

The chapter's coordinator re-parents this revision onto the head of ``int/ch8`` (``0025_override_pinned``)
when the lane is merged.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import security


revision = '0026_memory_ready_claim'
down_revision = '0024_memories_calendar'
branch_labels = None
depends_on = None

NEW_CLAIM_KINDS = ('memory_ready_set',)


def upgrade() -> None:
    security.seed_claim_kinds()


def downgrade() -> None:
    kinds = ', '.join(f"'{k}'" for k in NEW_CLAIM_KINDS)
    op.execute(f'DELETE FROM claim_kinds WHERE kind IN ({kinds})')  # nosec B608  the closed list above
