"""Library video: a video is a library item (additive; the cut-over is ``0037b_library_video_cutover``).

Revision ID: 0037_library_video
Revises: 0036_accounts

Chapter 14, lane B14. Everything chapter 14 stores, in one additive revision so no later lane writes a
migration; it drops nothing a reader of the code before it still uses (the project-wide ``mypy`` hook fails
a commit that removes a model attribute while a reader of it exists). The drops are ``0037b``'s.

Data step first (``schema_0037/apply.py``): a preflight that stops, naming the count, when a claim holds a
``subject_video_key`` (nothing writes one; a claim is append-only, so one found is never deleted); the log line
of the ``library_videos`` rows and of those in the trash; then ``DELETE FROM library_videos``, which cascades
``video_playables`` and the embedded ``media_tracks`` with their points. Prepared folders on disk are left to the
cache job's ``reap_orphans``. The first scan after the revision registers every video again as a library item
(a file no stored row holds is read again; erased originals keep their tombstones and are skipped).

New tables (``schema_0037/tables.py``, each with ``project_id`` and the forced row-level-security policy of
``schema_0010``, each going with its photo): ``video_frames``, ``video_object_tracks``, ``video_face_tracks``,
``video_captions``, ``video_caption_text`` and ``video_highlights``; and ``motion_clips``, the stream facts of
a Live photo's clip by its still's ``photo_key`` (D-F2-1).

The one drop: ``video_playables`` is keyed by ``photo_key`` (a video's photo or a Live still) instead of
``library_videos.video_key``. The revision is unreleased and edited in place; the table is empty after the data
step, so the re-key runs right after it (``schema_0037/changes.py``, ``PLAYABLE_REKEY``).

New columns: ``photos.media_kind`` and ``photo_state.media_kind`` (``photo`` or ``video``, constant default),
``photo_state.trim``, ``library_videos.photo_key`` (``NOT NULL``, unique, foreign key to ``photos`` with
``ON DELETE CASCADE``; added after the data step emptied the table), ``analysed_at``, ``analysis_version``,
``poster_t_s``, ``storyboard`` and ``analysed_to_s`` (the resume point); ``video_frames.still_key``,
``video_captions.external_ref`` and ``video_caption_text.speaker`` (in the new tables); ``faces.video_frame_key``
and ``track_no`` (the check says a track number needs a frame; it is empty until the tracks job runs); ``text_lines.video_frame_key``;
``photo_capture.content_identifier`` (PostgreSQL 18 ALTER TABLE, "ADD COLUMN": a constant default changes the
catalogue and rewrites no table, https://www.postgresql.org/docs/18/sql-altertable.html).

The closed lists of ``analysers.kind`` (``video_analysis``, ``video_tracks``, ``video_captions``,
``video_highlight``, ``video_objects``, ``video_transcript``), ``embedding_spaces.target`` (``video_frame``), ``video_playables.mode`` (``preview``,
``clip``, ``analysis``), ``photo_files.role`` and ``orphan_files.role`` (``subtitle``) and ``queue_controls.queue``
(``media_analyse``) are swapped; the claim kind ``video_trim`` is seeded into ``claim_kinds``.
The ``video_frame`` target needs no table here: a space's vector table is made at run time
(``src/services/embedding_spaces/ddl.py``). ``video_playables.mode`` also gains ``analysis`` (the progressive H.264 version a video whose codec the
decoder lacks is analysed from).

The indexes (``schema_0037/indexes.py``) and the plan statement (V1 to V12 of INTERFACE section 4) that needs
each: ``ix_photo_state_videos`` (V1), ``uq_library_videos_photo`` (V2), ``uq_video_frames_time`` (V3),
``ix_faces_video_track`` (V4), ``ix_text_lines_video_frame_key`` (V5), the primary key of
``video_face_tracks`` (statement 6), ``ix_video_face_tracks_exemplar`` (V7), ``uq_video_captions_track`` (V8, NULLS NOT
DISTINCT so a track with no language is one), the primary key of ``video_highlights`` (V10),
``ix_video_highlights_score`` (V11), the vector table's own indexes (V12) and ``ix_video_object_tracks_class``
(V18, the videos with a class). The moment search (L-VSR, ``schema_0037/moment_search.py``) adds ``ix_video_caption_text_words`` (V9) and
``ix_text_lines_video_words`` (V26) with the two ``SECURITY DEFINER`` key readers that serve them under row security. Four more are foreign-key indexes
no statement of the chapter reads: ``ix_faces_video_frame_key`` (the cascade of a deleted frame) and the project
columns of ``video_frames``, ``video_face_tracks``, ``video_captions`` and ``video_caption_text``.

Every index is built in the revision's transaction, not concurrently: the tables are new, or the index is on a
column this revision adds (PostgreSQL 18 CREATE INDEX). The caption text is folded with ``public.op_simple`` (the
library's one text search configuration, ``0022_search_unaccent``) in a generated stored column.

The downgrade drops the tables and the columns, removes the claim-kind row (it refuses, with the
foreign-key error, while a claim of that kind exists: claims are never deleted) and restores the old closed
lists ``NOT VALID``, so a row of a new value stays. The ``library_videos`` rows the upgrade deleted are not
restored: the next scan registers the videos again.

Official documentation read: PostgreSQL 18 ALTER TABLE, CREATE INDEX, generated columns
(https://www.postgresql.org/docs/18/ddl-generated-columns.html), partial indexes
(https://www.postgresql.org/docs/18/indexes-partial.html), GIN and btree_gin
(https://www.postgresql.org/docs/18/gin.html, https://www.postgresql.org/docs/18/btree-gin.html), CREATE POLICY
(https://www.postgresql.org/docs/18/sql-createpolicy.html), PL/pgSQL RAISE
(https://www.postgresql.org/docs/18/plpgsql-errors-and-messages.html); Alembic operations
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0037 import apply


revision = '0037_library_video'
down_revision = '0036_accounts'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
