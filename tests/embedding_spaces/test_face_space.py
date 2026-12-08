"""The face space of a library project: made with the project, never registered by hand."""

from __future__ import annotations

import uuid

import pytest

from src.clients.pe_encoder import served_encoder_for
from src.config.faces import FACE_SPACE_ENCODER, FRAME_ENGINE_FACE_RECOGNISER
from src.db.repos import embedding_spaces as repo, reindex_reads
from src.db.vector_ddl import TARGET_CODES, qualified, table_name
from src.db.vector_names import checked_table, lock_key_of
from src.domain.embedding_spaces import EmbeddingSpaceError, Role, Status, Target, space_key
from src.services.embedding_spaces import spaces
from src.services.embedding_spaces.catalog import load_catalog
from tests.embedding_spaces.test_catalog import _version


def _versions() -> tuple[repo.ModelVersionRow, repo.ModelVersionRow, repo.ModelVersionRow]:
    frame = _version('pe_core_l14_336')
    crop = _version('pe_core_l14_crop224')
    face = _version(*FACE_SPACE_ENCODER)
    return frame, crop, face


def test_a_library_gets_four_primary_ready_spaces_the_face_one_512_wide() -> None:
    frame, crop, face = _versions()
    rows = spaces.default_space_rows(
        uuid.uuid4(), frame=frame, crop=crop, created_by='t', face=face
    )
    assert [r.target for r in rows] == [Target.ITEM, Target.BOX, Target.FRAME, Target.FACE]
    assert {(r.role, r.status) for r in rows} == {(Role.PRIMARY, Status.READY)}
    by_target = {r.target: r for r in rows}
    assert by_target[Target.FACE].dim == 512
    assert by_target[Target.FACE].model_version_id == face.id
    assert by_target[Target.FACE].space_key == space_key(*FACE_SPACE_ENCODER)
    assert by_target[Target.FRAME].model_version_id == frame.id


def test_a_workspace_keeps_its_three_spaces() -> None:
    frame, crop, _face = _versions()
    rows = spaces.default_space_rows(uuid.uuid4(), frame=frame, crop=crop, created_by='t')
    assert [r.target for r in rows] == [Target.ITEM, Target.BOX, Target.FRAME]


@pytest.mark.asyncio
async def test_register_space_refuses_the_face_target_by_hand() -> None:
    with pytest.raises(EmbeddingSpaceError) as caught:
        await spaces.register_space(
            None,  # type: ignore[arg-type]  # refused before any query
            uuid.uuid4(),
            model_key='pe_core_l14_336',
            version=1,
            target=Target.FACE,
            created_by='t',
        )
    assert caught.value.code == 'embedding_space_target_fixed'
    assert caught.value.status == 409


@pytest.mark.asyncio
@pytest.mark.parametrize('target', [Target.ITEM, Target.BOX, Target.FRAME])
async def test_register_space_refuses_the_face_model_for_another_target(target: Target) -> None:
    with pytest.raises(EmbeddingSpaceError) as caught:
        await spaces.register_space(
            None,  # type: ignore[arg-type]  # refused before any query
            uuid.uuid4(),
            model_key=FACE_SPACE_ENCODER[0],
            version=FACE_SPACE_ENCODER[1],
            target=target,
            created_by='t',
        )
    assert caught.value.code == 'embedding_modality_mismatch'


def test_the_face_table_name_uses_the_letter_x() -> None:
    assert TARGET_CODES[Target.FACE] == 'x'
    assert table_name(7, 'face', 'arcface_w600k_r50_v1') == 'v7_x_arcface_w600k_r50_v1'
    face_table = qualified(7, 'face', 'arcface_w600k_r50_v1')
    assert checked_table(face_table) == face_table  # the readers accept the face space's table
    assert lock_key_of(face_table) == 7
    codes = list(TARGET_CODES.values())
    assert len(set(codes)) == len(codes)
    # the table pattern builds its character class from the codes: one lowercase letter each
    assert all(len(c) == 1 and 'a' <= c <= 'z' for c in codes), codes


def test_reindex_refuses_a_face_target() -> None:
    # Search reads the face space since lane K1a (the face form of vector_search); a reindex of faces
    # still refuses: face vectors come from the people pipeline, not the frame reindex.
    with pytest.raises(ValueError, match='face'):
        reindex_reads._shape(Target.FACE)
    with pytest.raises(ValueError, match='face'):
        reindex_reads.total_sql(Target.FACE)


def test_the_face_encoder_build_is_the_frame_engines_uint8_recogniser_at_112() -> None:
    build = served_encoder_for(Target.FACE)
    assert (build.model, build.size) == (FRAME_ENGINE_FACE_RECOGNISER, 112)
    face = {(e.model_key, e.version): e for e in load_catalog()}[FACE_SPACE_ENCODER]
    assert face.triton_image_model == build.model
    assert face.input_spec['image']['size'] == [build.size, build.size]
