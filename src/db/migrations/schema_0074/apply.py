"""The steps of revision 0074 (the revision file only calls them): move the retired policy switches into
the processing choice, and rename the ledger reasons of the stages left out.

Two data moves, both idempotent so the installed-database catch-up may replay them:

* ``project_settings``: ``ingest_policy.embedding.mode`` ``lazy`` or ``none`` and
  ``ingest_policy.clustering.automatic = false`` become stages of ``processing`` (design section 3.6 of
  ``docs/design/v080_rust/10_selectable_pipeline_plan.md``). The row's policy then says ``all`` and loses
  its ``clustering`` key, and its revision moves, so a client holding the old document is refused with a
  revision conflict instead of writing the retired fields back. A choice's ``clustering`` stage needs
  ``embed_crops`` (``STAGE_REQUIRES``), so ``lazy`` and ``none`` also turn ``clustering`` off: the choice
  must be one the rules accept, since a stored set that breaks them is refused at ingest.
* ``analysis_ledger``: ``text_reader`` ``skipped``/``text_disabled`` and a photo's ``face_detector``
  ``skipped``/``faces_disabled`` become ``skipped``/``stage_off``, so the backfill selector of the
  reprocess finds photos stored before this change. A video's ``face_detector`` row keeps its own reason
  (``faces_disabled``: the video analysis writes it). One row per stored photo, so it runs in key ranges
  of :data:`BATCH` photos, each its own statement, as the owner role.
"""

from __future__ import annotations

from typing import Final

import sqlalchemy as sa
from alembic import op


BATCH: Final = 50_000

_SETTINGS_UP: Final = """
WITH d AS (
    SELECT s.project_id,
           CASE WHEN p.kind = 'library' THEN '{"detect": true, "region": true, "embed_crops": true, "embed_frame": true, "ocr": true, "near_duplicates": true, "signals": true, "clustering": true, "previews": false}'::jsonb
                ELSE '{"detect": true, "region": true, "embed_crops": true, "embed_frame": true, "ocr": false, "near_duplicates": true, "signals": false, "clustering": true, "previews": false}'::jsonb END AS full_stages,
           COALESCE(s.ingest_policy #>> '{embedding,mode}', 'all') AS mode,
           COALESCE((s.ingest_policy #>> '{clustering,automatic}')::boolean, true) AS automatic
    FROM project_settings s JOIN projects p ON p.id = s.project_id
    WHERE s.ingest_policy IS NOT NULL
      AND (s.ingest_policy ? 'clustering' OR s.ingest_policy #>> '{embedding,mode}' IN ('lazy', 'none'))
), o AS (
    SELECT d.*,
           (CASE WHEN d.mode IN ('lazy', 'none')
                 THEN '{"embed_crops": false, "clustering": false}'::jsonb ELSE '{}'::jsonb END)
           || (CASE WHEN d.mode = 'none'
                    THEN '{"embed_frame": false, "near_duplicates": false}'::jsonb ELSE '{}'::jsonb END)
           || (CASE WHEN NOT d.automatic THEN '{"clustering": false}'::jsonb ELSE '{}'::jsonb END)
           AS turned_off
    FROM d
)
UPDATE project_settings s SET
    processing = CASE WHEN o.turned_off <> '{}'::jsonb THEN jsonb_build_object(
        'preset', 'custom',
        'stages', COALESCE(s.processing -> 'stages', o.full_stages) || o.turned_off)
        ELSE s.processing END,
    ingest_policy = CASE WHEN o.mode IN ('lazy', 'none')
        THEN jsonb_set(s.ingest_policy - 'clustering', '{embedding,mode}', '"all"')
        ELSE s.ingest_policy - 'clustering' END,
    revision = s.revision + 1
FROM o WHERE o.project_id = s.project_id
"""

_SETTINGS_DOWN: Final = """
UPDATE project_settings s SET
    ingest_policy = jsonb_set(
        jsonb_set(
            COALESCE(s.ingest_policy, '{}'::jsonb),
            '{embedding}',
            COALESCE(s.ingest_policy -> 'embedding', '{}'::jsonb) || jsonb_build_object('mode',
                CASE WHEN (s.processing #>> '{stages,embed_frame}') = 'false' THEN 'none'
                     WHEN (s.processing #>> '{stages,embed_crops}') = 'false' THEN 'lazy'
                     ELSE COALESCE(s.ingest_policy #>> '{embedding,mode}', 'all') END)),
        '{clustering}',
        jsonb_build_object('automatic', (s.processing #>> '{stages,clustering}') <> 'false')),
    processing = jsonb_build_object(
        'preset', 'custom',
        'stages', (s.processing -> 'stages')
            || '{"embed_crops": true, "embed_frame": true, "clustering": true}'::jsonb),
    revision = s.revision + 1
WHERE s.processing IS NOT NULL
  AND ((s.processing #>> '{stages,embed_crops}') = 'false'
       OR (s.processing #>> '{stages,embed_frame}') = 'false'
       OR (s.processing #>> '{stages,clustering}') = 'false')
"""

# (kind, reason before, reason after, only photos). A video's faces row keeps its own reason.
_LEDGER_MOVES: Final = (
    ('text_reader', 'text_disabled', 'stage_off', False),
    ('face_detector', 'faces_disabled', 'stage_off', True),
)


def _ledger_batches(sql: str, kind: str, before: str, after: str, *, photos_only: bool) -> None:
    """Run ``sql`` over the ledger rows of ``kind`` in key ranges. ``:lo`` and ``:hi`` bound the
    photo key; the rows already moved are not matched again."""
    conn = op.get_bind()
    where = "WHERE kind = :kind AND state = 'skipped' AND reason = :before " + (
        "AND photo_key IN (SELECT photo_key FROM photos WHERE media_kind = 'photo')"
        if photos_only
        else ''
    )
    low, high = conn.execute(
        sa.text(f'SELECT min(photo_key), max(photo_key) FROM analysis_ledger {where}'),  # nosec B608  fixed fragments, values are bound
        {'kind': kind, 'before': before},
    ).one()
    if low is None:
        return
    for start in range(int(low), int(high) + 1, BATCH):
        conn.execute(
            sa.text(sql.format(where=where)),  # nosec B608  fixed fragments, values are bound
            {
                'kind': kind,
                'before': before,
                'after': after,
                'lo': start,
                'hi': start + BATCH - 1,
            },
        )


_MOVE_SQL: Final = (
    'UPDATE analysis_ledger SET reason = :after, updated_at = now() {where} '
    'AND photo_key BETWEEN :lo AND :hi'
)


def upgrade_all() -> None:
    op.execute(_SETTINGS_UP)
    for kind, before, after, photos_only in _LEDGER_MOVES:
        _ledger_batches(_MOVE_SQL, kind, before, after, photos_only=photos_only)


def downgrade_all() -> None:
    """Move the three switches back into the policy and the ledger reasons back; the ``detector`` and
    ``signals`` ``stage_off`` rows (new in this revision) are deleted. A stage with no old switch
    (``ocr``, ``signals``, ``previews``...) keeps its value in ``processing``."""
    op.execute(_SETTINGS_DOWN)
    for kind, before, after, photos_only in _LEDGER_MOVES:
        _ledger_batches(_MOVE_SQL, kind, after, before, photos_only=photos_only)
    op.execute(
        "DELETE FROM analysis_ledger WHERE kind IN ('detector', 'signals') "
        "AND state = 'skipped' AND reason = 'stage_off'"
    )
