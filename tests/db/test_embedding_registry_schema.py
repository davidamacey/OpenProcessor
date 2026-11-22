"""The embedding registry: one primary space per target, immutable model versions."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from _research_seed import make_model_version, make_project, make_space
from psycopg import errors


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db


@pytest.fixture
def conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        yield c


@pytest.fixture
def project(conn):
    return make_project(conn, f'p{uuid.uuid4().hex[:12]}')


@pytest.fixture
def version(conn):
    return make_model_version(conn, f'm{uuid.uuid4().hex[:10]}')


def test_a_second_primary_for_one_target_is_a_unique_violation(conn, project, version) -> None:
    make_space(conn, project, version, 'first_v1')
    with pytest.raises(errors.UniqueViolation, match='uq_embedding_spaces_one_primary'):
        make_space(conn, project, version, 'second_v1')
    # another target, or a non-primary role, is fine
    make_space(conn, project, version, 'second_v1', role='optional')
    make_space(conn, project, version, 'third_v1', target='item_text', vector_field='emb_text')


def test_a_primary_space_must_be_ready(conn, project, version) -> None:
    with pytest.raises(errors.CheckViolation, match='primary_is_ready'):
        make_space(conn, project, version, 'early_v1', status='building')


def test_a_vector_table_name_belongs_to_one_space(conn, project, version) -> None:
    make_space(conn, project, version, 'first_v1', role='optional')
    make_space(conn, project, version, 'box_v1', target='box', role='optional')
    with pytest.raises(errors.UniqueViolation, match='uq_embedding_spaces_vector_table'):
        conn.execute(
            'UPDATE embedding_spaces SET vector_table = (SELECT vector_table FROM embedding_spaces '
            "WHERE space_key = 'box_v1' AND project_id = %s) WHERE space_key = 'first_v1' "
            'AND project_id = %s',
            (project, project),
        )
    # a box and an item space may share a key: the target is in the table name (vector_field is
    # unique per project, so this row names its own)
    make_space(
        conn,
        project,
        version,
        'box_v1',
        target='item',
        role='optional',
        vector_field='emb_item_box_v1',
    )


def test_a_model_version_refuses_an_input_spec_update(conn, version) -> None:
    with pytest.raises(errors.IntegrityConstraintViolation, match='only status and the parity'):
        conn.execute(
            """UPDATE embedding_model_versions SET input_spec = '{"x": 1}' WHERE id = %s""",
            (version,),
        )


def test_the_parity_is_recorded_once_and_the_status_moves(conn, version) -> None:
    conn.execute(
        'UPDATE embedding_model_versions SET engine_parity_min_cos = 0.998 WHERE id = %s',
        (version,),
    )
    with pytest.raises(errors.IntegrityConstraintViolation, match='recorded once'):
        conn.execute(
            'UPDATE embedding_model_versions SET engine_parity_min_cos = 0.9 WHERE id = %s',
            (version,),
        )
    conn.execute(
        "UPDATE embedding_model_versions SET status = 'deprecated' WHERE id = %s", (version,)
    )


def test_a_model_version_needs_its_triton_models_for_its_modalities(conn) -> None:
    with pytest.raises(errors.CheckViolation, match='text_model'):
        conn.execute(
            'INSERT INTO embedding_model_versions (model_key, version, modalities, native_dim, '
            'distance, input_spec, input_spec_sha256, weights_ref, weights_sha256, precision, '
            "triton_image_model, licence, status, created_by) VALUES ('textless', 1, "
            "ARRAY['image', 'text'], 512, 'cosine', '{}', 's', 'r', 'w', 'fp16', 'img', 'mit', "
            "'available', 'test')"
        )


def test_a_model_version_in_use_cannot_be_deleted(conn, project, version) -> None:
    make_space(conn, project, version, 'used_v1')
    with pytest.raises(errors.RestrictViolation):
        conn.execute('DELETE FROM embedding_model_versions WHERE id = %s', (version,))


def test_an_evaluation_of_a_space_against_itself_is_refused(conn, project, version) -> None:
    """The table has no 0.7.0 writer; this schema test stands in for its reader."""
    base = make_space(conn, project, version, 'base_v1')
    cand = make_space(conn, project, version, 'cand_v1', role='candidate', status='building')
    insert = (
        'INSERT INTO embedding_evaluation_runs (project_id, baseline_space_id, candidate_space_id, '
        'protocol, sample_spec, metrics, verdict, created_by) VALUES (%s, %s, %s, '
        "'label_consistency_v1', '{}', '{}', 'tie', 'test')"
    )
    conn.execute(insert, (project, base, cand))
    with pytest.raises(errors.CheckViolation, match='distinct_spaces'):
        conn.execute(insert, (project, base, base))


def test_a_space_has_no_search_index_columns(conn) -> None:
    columns = {
        r[0]
        for r in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'embedding_spaces'"
        )
    }
    assert 'vector_field' in columns
    assert not {'index_role', 'state_field', 'nested_path'} & columns


def test_two_spaces_of_one_project_cannot_share_a_vector_field(conn, project, version) -> None:
    make_space(conn, project, version, 'first_v1', role='optional', vector_field='shared')
    with pytest.raises(errors.UniqueViolation, match='uq_embedding_spaces_vector_field'):
        make_space(
            conn,
            project,
            version,
            'frame_v1',
            target='frame',
            role='optional',
            vector_field='shared',
        )
    other = make_project(conn, f'p{uuid.uuid4().hex[:12]}')
    make_space(conn, other, version, 'first_v1', role='optional', vector_field='shared')
