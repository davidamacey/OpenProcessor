"""The frozen literals and statements of revision 0077 (the revision file only calls :mod:`apply`).

The names are written out here and never imported from the live code, whose values may change again: a released
revision must keep doing what it did. What moves (plan 13, ``docs/design/v080_rust/13_video_stage_choice_plan.md``
sections 4.2, 4.12 and 4.13):

* the library's video choice (``project_settings.video_processing``) and the columns of a video that say what
  it was asked to run, what its stored frames were made with, whether a re-analysis is open and which losses the
  person confirmed for it and what an engine's last refusal of its tasks was made under (``library_videos``);
* the partial index the nightly re-open pass reads (``ix_analysis_ledger_reopen``) and the ``project_state`` key it
  keeps its place in (``video_reopen_cursor``);
* the stages a stored analysis ran, for every video analysed before choices were recorded;
* the reason of a video's skipped ``face_detector`` ledger row: ``faces_disabled`` becomes ``stage_off``, the one
  spelling a photo's row already has.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0051.changes import swap_check


#: The ledger refusals a video's analysis can end in that a later night may re-open (plan 13 section 4.12).
REOPEN_REASONS: Final = (
    'video_choice_invalid',
    'model_missing',
    'video_engine_lacks_tasks',
    'video_tasks_rejected',
    'would_drop_outputs',
)
REOPEN_INDEX: Final = 'ix_analysis_ledger_reopen'

FACES_OFF_BEFORE: Final = 'faces_disabled'
FACES_OFF_AFTER: Final = 'stage_off'

ADD_COLUMNS: Final = (
    'ALTER TABLE project_settings ADD COLUMN IF NOT EXISTS video_processing jsonb NULL',
    (
        'ALTER TABLE library_videos '
        'ADD COLUMN IF NOT EXISTS requested_choice jsonb NULL, '
        'ADD COLUMN IF NOT EXISTS analysed_choice jsonb NULL, '
        'ADD COLUMN IF NOT EXISTS analysed_stages text[] NULL, '
        'ADD COLUMN IF NOT EXISTS sample_every_s real NULL, '
        'ADD COLUMN IF NOT EXISTS reanalyse_from_zero boolean NOT NULL DEFAULT false, '
        'ADD COLUMN IF NOT EXISTS confirmed_losses jsonb NULL, '
        'ADD COLUMN IF NOT EXISTS refusal_basis text NULL'
    ),
)
DROP_COLUMNS: Final = (
    (
        'ALTER TABLE library_videos '
        'DROP COLUMN IF EXISTS refusal_basis, '
        'DROP COLUMN IF EXISTS confirmed_losses, '
        'DROP COLUMN IF EXISTS reanalyse_from_zero, '
        'DROP COLUMN IF EXISTS sample_every_s, '
        'DROP COLUMN IF EXISTS analysed_stages, '
        'DROP COLUMN IF EXISTS analysed_choice, '
        'DROP COLUMN IF EXISTS requested_choice'
    ),
    'ALTER TABLE project_settings DROP COLUMN IF EXISTS video_processing',
)

_REASON_LIST: Final = ', '.join(f"'{r}'" for r in REOPEN_REASONS)
CREATE_REOPEN_INDEX: Final = (
    f'CREATE INDEX IF NOT EXISTS {REOPEN_INDEX} ON analysis_ledger (project_id, kind, photo_key) '
    f"WHERE state IN ('failed', 'skipped') AND reason IN ({_REASON_LIST})"
)
DROP_REOPEN_INDEX: Final = f'DROP INDEX IF EXISTS {REOPEN_INDEX}'

#: The video rows of the stored-stages move, in key ranges of ``library_videos.video_key`` (``:lo``, ``:hi``). What
#: every analysis before choices were recorded ran: the object detector, the whole-frame vectors and the text, and the
#: faces when the video's ``face_detector`` row says they ran, in the canonical stage order.
STAGES_BOUNDS: Final = (
    'SELECT min(video_key), max(video_key) FROM library_videos '
    'WHERE analysed_at IS NOT NULL AND analysed_stages IS NULL'
)
STAGES_MOVE: Final = (
    'UPDATE library_videos v SET analysed_stages = array_remove(ARRAY['
    "'detect', "
    'CASE WHEN EXISTS (SELECT 1 FROM analysis_ledger l WHERE l.photo_key = v.photo_key '
    "AND l.kind = 'face_detector' AND l.state = 'done') THEN 'faces' END, "
    "'embed_frame', 'ocr'], NULL) "
    'WHERE v.analysed_at IS NOT NULL AND v.analysed_stages IS NULL '
    'AND v.video_key BETWEEN :lo AND :hi'
)

#: The video rows of the ledger move, in key ranges of the photo key (``:lo``, ``:hi``); ``:before`` and ``:after``
#: are the reasons, so one pair of statements serves the upgrade and, reversed, the downgrade.
LEDGER_BOUNDS: Final = (
    'SELECT min(l.photo_key), max(l.photo_key) FROM analysis_ledger l JOIN photos p ON p.photo_key = l.photo_key '
    "WHERE l.kind = 'face_detector' AND l.state = 'skipped' AND l.reason = :before "
    "AND p.media_kind = 'video'"
)
LEDGER_MOVE: Final = (
    'UPDATE analysis_ledger l SET reason = :after, updated_at = now() '
    "WHERE l.kind = 'face_detector' AND l.state = 'skipped' AND l.reason = :before "
    'AND l.photo_key BETWEEN :lo AND :hi '
    "AND l.photo_key IN (SELECT photo_key FROM photos WHERE media_kind = 'video')"
)

#: The ``project_state`` keys the check allowed before this revision, and with the nightly re-open pass's cursor (a
#: PostgreSQL row, not a Valkey key: Valkey is only the task broker).
STATE_KEYS_BEFORE: Final = (
    'cluster_refresh',
    'region_drain',
    'region_dependency_health',
    'vlm_external_ack',
    'open_vocab_gate',
    'region_text_vote_marker',
)
CURSOR_KEY: Final = 'video_reopen_cursor'
STATE_KEYS_AFTER: Final = (*STATE_KEYS_BEFORE, CURSOR_KEY)
WIDEN_STATE_KEYS: Final = swap_check('project_state', 'key', 'key', STATE_KEYS_AFTER)
#: The rows of the new key go first, so the old check validates.
NARROW_STATE_KEYS: Final = (
    f"DELETE FROM project_state WHERE key = '{CURSOR_KEY}'",  # nosec B608  constant
    *swap_check('project_state', 'key', 'key', STATE_KEYS_BEFORE),
)
