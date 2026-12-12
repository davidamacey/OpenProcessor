"""The frozen literals, statements and body rewrites of revision 0076 (the revision file only calls :mod:`apply`).

The names are written out here and never imported from the live code, whose values may change again: a released
revision must keep doing what it did. What moves (plan 13, ``docs/design/v080_rust/13_video_stage_choice_plan.md``
sections 4.6, 4.7 and 4.13):

* ``detections.keypoints``, the flat ``x, y, visibility`` triples of a pose item, with the check that its length is
  a multiple of three;
* the stored ``processing`` documents, which gain ``pose`` and ``open_vocab`` (the shape check of a stored choice
  requires every key); a project whose active open-vocabulary set said ``run_on_ingest`` gets ``open_vocab`` on;
* the key ``run_on_ingest``, which leaves every stored body of an open-vocabulary set (the stage replaces it).
"""

from __future__ import annotations

from typing import Any, Final


KEYPOINTS_CHECK: Final = 'ck_detections_keypoints'
LOCK_TIMEOUT: Final = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve, so
a lock that cannot be had fails the upgrade (which can be run again) instead of stalling the deployment."""

#: The DDL, in the revision's transaction under ``SET LOCAL lock_timeout``. The ``ADD CONSTRAINT`` holds ``ACCESS
#: EXCLUSIVE`` on ``detections`` until its transaction ends, so it is only added ``NOT VALID`` (no scan).
ADD_KEYPOINTS: Final = (
    'ALTER TABLE detections ADD COLUMN IF NOT EXISTS keypoints real[] NULL',
    f'ALTER TABLE detections DROP CONSTRAINT IF EXISTS {KEYPOINTS_CHECK}',
    (
        f'ALTER TABLE detections ADD CONSTRAINT {KEYPOINTS_CHECK} '
        'CHECK (keypoints IS NULL OR cardinality(keypoints) % 3 = 0) NOT VALID'
    ),
)
#: The scan, run in an autocommit block after the DDL committed: ``VALIDATE CONSTRAINT`` takes ``SHARE UPDATE
#: EXCLUSIVE``, which lets reads and writes go on.
VALIDATE_KEYPOINTS: Final = f'ALTER TABLE detections VALIDATE CONSTRAINT {KEYPOINTS_CHECK}'
DROP_KEYPOINTS: Final = (
    f'ALTER TABLE detections DROP CONSTRAINT IF EXISTS {KEYPOINTS_CHECK}',
    'ALTER TABLE detections DROP COLUMN IF EXISTS keypoints',
)

RUN_ON_INGEST: Final = 'run_on_ingest'

#: The stages of ``full`` for a project that never stored a choice (it reads as ``full``), as revision 0072 wrote
#: them, with the two new keys off. ``faces`` is not stored (a library keeps it in its own setting).
FULL_STAGES: Final = {
    'library': (
        '{"detect": true, "pose": false, "open_vocab": false, "region": true, "embed_crops": true, '
        '"embed_frame": true, "ocr": true, "near_duplicates": true, "signals": true, '
        '"clustering": true, "previews": false}'
    ),
    'workspace': (
        '{"detect": true, "pose": false, "open_vocab": false, "region": true, "embed_crops": true, '
        '"embed_frame": true, "ocr": false, "near_duplicates": true, "signals": false, '
        '"clustering": true, "previews": false}'
    ),
}

#: One statement over ``project_settings`` (one row per project; the two ``full`` documents are filled in below). A stored object-shaped document gains the two
#: keys (``pose`` off; ``open_vocab`` on for a project whose active set ran on ingest); a project with no stored
#: choice and such a set gets the whole ``full`` document with ``open_vocab`` on; every other row is left alone, so a
#: rerun changes nothing. A stored value that is no object is not repaired: the reader refuses it.
_STAGES_UP: Final = """
WITH prompts AS (
    SELECT DISTINCT a.project_id FROM config_activations a
    JOIN config_revisions r ON r.config_id = a.config_id AND r.revision = a.revision
    WHERE a.axis = 'open_vocab' AND a.kind = 'open_vocab_set'
      AND r.body @> '{"run_on_ingest": true}'::jsonb
),
base AS (
    SELECT s.project_id, p.kind, s.processing,
           (a.project_id IS NOT NULL) AS prompts_on
    FROM project_settings s
    JOIN projects p ON p.id = s.project_id
    LEFT JOIN prompts a ON a.project_id = s.project_id
    WHERE (jsonb_typeof(s.processing) = 'object'
           AND jsonb_typeof(s.processing -> 'stages') = 'object'
           AND NOT (s.processing -> 'stages' ? 'pose' AND s.processing -> 'stages' ? 'open_vocab'))
       OR (s.processing IS NULL AND a.project_id IS NOT NULL)
)
UPDATE project_settings s SET
    processing = jsonb_build_object(
        'preset', CASE WHEN b.prompts_on THEN 'custom' ELSE COALESCE(s.processing ->> 'preset', 'custom') END,
        'stages', COALESCE(s.processing -> 'stages',
                           CASE WHEN b.kind = 'library' THEN '__LIBRARY__'::jsonb
                                ELSE '__WORKSPACE__'::jsonb END)
                  || jsonb_build_object(
                      'pose', COALESCE((s.processing -> 'stages' ->> 'pose')::boolean, false),
                      'open_vocab', b.prompts_on
                                    OR COALESCE((s.processing -> 'stages' ->> 'open_vocab')::boolean, false))),
    revision = s.revision + 1
FROM base b WHERE b.project_id = s.project_id
"""

STAGES_UP: Final = _STAGES_UP.replace('__LIBRARY__', FULL_STAGES['library']).replace(
    '__WORKSPACE__', FULL_STAGES['workspace']
)

#: The revisions that hold the key, read before the rewrite (``config_revisions`` is append-only by trigger).
BODIES_WITH_KEY: Final = (
    'SELECT r.config_id, r.revision, r.body FROM config_revisions r '
    "JOIN config_documents d ON d.id = r.config_id WHERE d.kind = 'open_vocab_set' "
    "AND r.body ? 'run_on_ingest'"
)
ALL_BODIES: Final = (
    'SELECT r.config_id, r.revision, r.body FROM config_revisions r '
    "JOIN config_documents d ON d.id = r.config_id WHERE d.kind = 'open_vocab_set'"
)
UPDATE_BODY: Final = (
    'UPDATE config_revisions SET body = CAST(:body AS jsonb), body_sha256 = :sha '
    'WHERE config_id = :config_id AND revision = :revision'
)
#: The ``(config_id, revision)`` of each set revision that is the active one of a project whose stored choice has
#: ``open_vocab`` on: what ``run_on_ingest`` says again on the way down.
ACTIVE_ON: Final = (
    'SELECT DISTINCT a.config_id, a.revision FROM config_activations a '
    'JOIN project_settings s ON s.project_id = a.project_id '
    "WHERE a.axis = 'open_vocab' AND a.kind = 'open_vocab_set' "
    "AND s.processing -> 'stages' ->> 'open_vocab' = 'true'"
)

#: Down: the two keys leave every stored object-shaped choice. The revision moves, so a client holding the old
#: document is refused with a revision conflict instead of writing the new keys back.
STAGES_DOWN: Final = """
UPDATE project_settings SET
    processing = jsonb_set(processing, '{stages}', (processing -> 'stages') - 'pose' - 'open_vocab'),
    revision = revision + 1
WHERE jsonb_typeof(processing) = 'object' AND jsonb_typeof(processing -> 'stages') = 'object'
  AND (processing -> 'stages' ? 'pose' OR processing -> 'stages' ? 'open_vocab')
"""


def without_run_on_ingest(body: Any) -> dict[str, Any] | None:
    """``body`` with the key removed; ``None`` when there is nothing to remove (a rerun changes nothing)."""
    if not isinstance(body, dict) or RUN_ON_INGEST not in body:
        return None
    return {k: v for k, v in body.items() if k != RUN_ON_INGEST}


def with_run_on_ingest(body: Any, value: bool) -> dict[str, Any] | None:
    """``body`` with ``run_on_ingest`` set to ``value``; ``None`` when it already says so."""
    if not isinstance(body, dict) or body.get(RUN_ON_INGEST) is value:
        return None
    return {**body, RUN_ON_INGEST: value}
