"""The ``video_track`` target of the embedding registry (plan 14 section 4.8, card TK11a) with no database.

A guard over the vocabularies: every list that names ``video_frame`` names ``video_track`` too, so a new target cannot
be half added. The statements that need a server (the plans, the repository against a table) are
``tests/db/test_video_track_vector_plans.py`` and ``tests/library/test_video_window_store_db.py``, pending the wave."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.clients.pe_encoder import served_encoder_for
from src.db import vector_ddl
from src.db.models.embeddings import SPACE_TARGETS
from src.db.repos import reindex_reads, vector_search, video_track_vectors
from src.domain.display_names import SPACE_TARGET_LABELS
from src.domain.embedding_spaces import ANALYSIS_TARGETS, Target
from src.services import core_library
from src.services.embedding_spaces import spaces, switch
from src.services.embedding_spaces.encoder_guard import served_build_for
from src.services.erasure import catalogue, runner
from src.services.library import encoder as library_encoder
from tests._fake_args import fake_session


def test_the_target_is_in_every_vocabulary_that_lists_the_video_frame_target() -> None:
    assert Target.VIDEO_TRACK.value in SPACE_TARGETS
    assert Target.VIDEO_TRACK.value in SPACE_TARGET_LABELS
    assert set(SPACE_TARGETS) == {t.value for t in Target}
    assert set(SPACE_TARGET_LABELS) == {t.value for t in Target}
    assert Target.VIDEO_TRACK in vector_ddl.TARGET_CODES
    assert len(set(vector_ddl.TARGET_CODES.values())) == len(Target)
    assert Target.VIDEO_TRACK in switch.TARGETS
    assert Target.VIDEO_TRACK in core_library._TARGET_USE
    assert Target.VIDEO_TRACK in library_encoder._NOUN
    assert Target.VIDEO_FRAME in ANALYSIS_TARGETS
    assert Target.VIDEO_TRACK in ANALYSIS_TARGETS
    assert not {Target.ITEM, Target.BOX, Target.FRAME, Target.FACE} & ANALYSIS_TARGETS


def test_the_table_of_a_track_space_has_its_own_code_and_the_shape_of_every_space() -> None:
    frame = vector_ddl.create_statements(12, 'frame', 'enc_a', 1024, app_role='op_app')
    track = vector_ddl.create_statements(12, 'video_track', 'enc_a', 1024, app_role='op_app')
    assert vector_ddl.qualified(12, 'video_track', 'enc_a') == 'vec.v12_k_enc_a'
    stats = vector_ddl.size_statements(12, 'frame', 'enc_a')
    assert [s.replace('v12_k_enc_a', 'T') for s in track] == [
        s.replace('v12_f_enc_a', 'T') for s in frame[: len(frame) - len(stats)]
    ], 'the same table, storage setting, row security and grant; the stats count no tracks'


def test_the_crop_encoder_makes_a_video_tracks_vector_for_a_library_and_a_workspace() -> None:
    from src.services.core_encoder import ENCODER_KEYS, encoder_of

    assert served_encoder_for(Target.VIDEO_TRACK) == served_encoder_for(Target.BOX)
    assert served_encoder_for(Target.VIDEO_TRACK) != served_encoder_for(Target.FRAME)
    for key in ENCODER_KEYS:
        library = encoder_of(key)
        assert served_build_for(Target.VIDEO_TRACK, library) == served_build_for(
            Target.BOX, library
        )


def test_a_library_gets_a_video_track_space_made_by_the_crop_encoder() -> None:
    def version(key: str) -> Any:
        return SimpleNamespace(
            id=key, model_key=key, version=1, native_dim=1024, modalities=['image']
        )

    frame, crop = version('frame_enc'), version('crop_enc')
    rows = spaces.default_space_rows(
        uuid.uuid4(), frame=frame, crop=crop, created_by='t', videos=True
    )
    by_target = {row.target: row for row in rows}
    assert by_target[Target.VIDEO_TRACK].model_version_id == by_target[Target.BOX].model_version_id
    assert by_target[Target.VIDEO_TRACK].space_key == by_target[Target.BOX].space_key
    assert by_target[Target.VIDEO_TRACK].role.value == 'primary'
    plain = spaces.default_space_rows(uuid.uuid4(), frame=frame, crop=crop, created_by='t')
    assert Target.VIDEO_TRACK not in {row.target for row in plain}  # a workspace has no videos


@pytest.mark.asyncio
async def test_a_video_track_space_is_not_registered_by_hand() -> None:
    from src.domain.embedding_spaces import EmbeddingSpaceError

    with pytest.raises(EmbeddingSpaceError) as caught:
        await spaces.register_space(
            None,  # type: ignore[arg-type]  # refused before the session is touched
            uuid.uuid4(),
            model_key='x',
            version=1,
            target=Target.VIDEO_TRACK,
            created_by='t',
        )
    assert caught.value.code == 'embedding_space_target_fixed'


def test_a_build_finds_no_subject_for_a_target_the_analysis_fills() -> None:
    import asyncio

    for target in ANALYSIS_TARGETS:
        assert asyncio.run(reindex_reads.count_subjects(fake_session(), uuid.uuid4(), target)) == 0
        assert (
            asyncio.run(
                reindex_reads.page_docs(
                    fake_session(),
                    uuid.uuid4(),
                    target,
                    'vec.v1_k_x',
                    after=0,
                    limit=1,
                    missing_only=True,
                )
            )
            == []
        )


def test_the_vector_search_reads_a_video_track_space_by_its_track_key() -> None:
    source, subject = vector_search._from(Target.VIDEO_TRACK)
    assert source.startswith(
        'video_object_tracks s JOIN photo_state ps ON ps.photo_key = s.photo_key'
    )
    assert 'ps.trashed_at IS NULL' in source
    assert subject == 's.track_key'
    assert vector_search._columns(Target.VIDEO_TRACK).startswith('s.track_key AS item_key')
    sql = vector_search.exact_sql(Target.VIDEO_TRACK, 'vec.v12_k_enc_a', '', None)
    assert 'JOIN vec.v12_k_enc_a v ON v.subject_key = s.track_key' in sql
    with pytest.raises(ValueError, match='video-track'):
        vector_search._from(Target.ITEM_TEXT)


def test_the_nearest_tracks_statement_is_an_index_ordered_keyset_page() -> None:
    first = video_track_vectors.nearest_sql('vec.v12_k_enc_a', after=False)
    page = video_track_vectors.nearest_sql('vec.v12_k_enc_a', after=True)
    for sql in (first, page):
        assert 'ORDER BY d, t.track_key LIMIT :k' in sql
        assert 'OFFSET' not in sql
        assert 't.project_id = :project AND v.project_id = :project' in sql
        assert 'ps.trashed_at IS NULL' in sql
        assert 'JOIN vec.v12_k_enc_a v ON v.subject_key = t.track_key' in sql
        assert 'v.embedding <=> CAST(:vector AS halfvec) AS d' in sql
    assert ':after_distance' not in first
    assert '(v.embedding <=> CAST(:vector AS halfvec), t.track_key) > (' in page


def test_a_table_name_that_is_not_a_vector_table_never_reaches_the_statement() -> None:
    with pytest.raises(vector_ddl.VectorDdlError):
        video_track_vectors.nearest_sql('public.video_object_tracks', after=False)


def test_the_erasure_deletes_a_video_track_space_by_the_tracks_read_in_the_statement() -> None:
    assert catalogue.video_track_vector_delete_statement(12, 'crop_pe') == (
        'DELETE FROM vec.v12_k_crop_pe WHERE subject_key IN '
        '(SELECT track_key FROM video_object_tracks WHERE photo_key = ANY(:keys))'
    )
    from src.db.repos import library_media_trash as repo

    project: Any = SimpleNamespace(lock_key=12)
    rows: Any = SimpleNamespace(item_keys=(1,), box_keys=(2,), face_keys=(3,), photo_keys=(4, 5, 6))
    videos = repo.VideosOfChunk((5,), 0)
    statement, keys = runner._vector_delete(project, 'video_track', 'crop_pe', rows, videos)
    assert 'video_object_tracks' in statement
    assert keys == (5,), "a track space is by the chunk's videos, not by every photo"
