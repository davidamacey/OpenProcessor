"""A read by a list of keys that names no project still leads with an index, as the application role.

Pending the wave run: needs PostgreSQL 18. Row-level security gives every project-owned table one policy,
``(SELECT op_scope_is_deployment()) OR project_id = (SELECT op_scope_project())``, which is never an index
condition (docs/performance/rls_and_query_plans.md). A key-list read (``key = ANY(:keys)``, or a join
to ``unnest(:keys)``) that does not name ``project_id`` is therefore safe and fast only when the key
column, or an equality beside it, is the leading column of an index of the table: the index condition
is the key, and the policy is a cheap filter on the rows it found. Where the leading index column is
``project_id`` (the public id and storage key of ``photos``) the read must name the project; those
statements are tested where they live (``test_project_predicate_plans.py``, ``test_erasure_copy_plans.py``,
``test_backup_plans.py``).

Each case is the access shape of the key-list statements of one table (the table, the equalities beside the
key and the key list; the rest of such a statement does not change how the key is looked up). The tables are
empty and ``enable_seqscan`` is off, so the planner shows every index condition it is able to build: a case
fails when the key list is only a filter, whatever the table's size.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _research_seed import make_project
from _site_plan import plan_of
from sqlalchemy import BigInteger

from src.db.base import Base


pytestmark = pytest.mark.db

_ONE_UUID = "'00000000-0000-0000-0000-000000000001'::uuid"
# Constants only: a volatile element such as ``gen_random_uuid()`` keeps the whole list out of an index condition.
_TWO_UUID = "'00000000-0000-0000-0000-000000000002'::uuid"
_ENTITIES = 'entity_key = ANY(ARRAY[1, 2]::bigint[])'
_ARRAYS = {
    'BIGINT': 'ARRAY[1, 2, 3]::bigint[]',
    'INTEGER': 'ARRAY[1, 2, 3]::integer[]',
    'UUID': f'ARRAY[{_ONE_UUID}, {_TWO_UUID}]',
    'TEXT': "ARRAY['a', 'b']::text[]",
}
_PHOTO = "subject_kind = 'photo'"

# (table, extra equalities, columns that must be index conditions); the key list is on the last column.
SHAPES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ('analysis_ledger', '', ('photo_key',)),
    ('box_state', '', ('item_key',)),
    ('box_state', '', ('box_key',)),
    ('calendar_events', '', ('calendar_event_key',)),
    ('calendar_matches', '', ('calendar_event_key',)),
    ('calendar_matches', '', ('event_entity_key',)),
    ('claims', '', ('photo_key',)),
    ('claims', '', ('subject_entity_key',)),
    ('class_opinions', '', ('item_key',)),
    ('cluster_identities', '', ('cluster_uid',)),
    # a clustering partition belongs to one project, and its rows lead the index
    ('cluster_memberships', f'partition_id = {_ONE_UUID}', ('partition_id', 'subject_key')),
    ('cluster_memberships', f'partition_id = {_ONE_UUID}', ('partition_id', 'cluster_uid')),
    ('partition_clusters', f'partition_id = {_ONE_UUID}', ('partition_id', 'cluster_uid')),
    ('detections', '', ('item_key',)),
    ('detections', '', ('photo_key',)),
    ('entities', '', ('entity_key',)),
    ('entity_edges', f'{_PHOTO} AND {_ENTITIES}', ('entity_key', 'subject_key')),
    ('entity_state', '', ('entity_key',)),
    ('entity_state', '', ('parent_key',)),
    ('event_meanings', '', ('entity_key',)),
    ('exclusion_audit', '', ('rule_key',)),
    ('exclusion_candidates', '', ('photo_key',)),
    ('exclusion_candidates', '', ('rule_key',)),
    ('exclusion_rules', '', ('rule_key',)),
    ('face_state', '', ('face_key',)),
    ('face_state', '', ('person_entity_key',)),
    ('faces', '', ('face_key',)),
    ('faces', '', ('photo_key',)),
    ('faces', '', ('video_frame_key',)),
    ('ingest_sources', '', ('id',)),
    ('item_state', '', ('item_key',)),
    ('item_state', '', ('photo_key',)),
    ('items', '', ('item_key',)),
    ('items', '', ('photo_key',)),
    ('library_videos', '', ('photo_key',)),
    ('meaning_keep_out', '', ('photo_key',)),
    ('meaning_details', '', ('entity_key',)),
    ('media_track_points', '', ('track_key',)),
    ('media_tracks', '', ('track_key',)),
    ('membership_state', f'{_PHOTO} AND {_ENTITIES}', ('entity_key', 'subject_key')),
    ('membership_state', f'{_PHOTO}', ('entity_key',)),
    ('memory_details', '', ('event_entity_key',)),
    ('memory_member_details', '', ('photo_key',)),
    ('motion_clips', '', ('photo_key',)),
    ('near_dup_groups', '', ('id',)),
    ('near_dup_groups', '', ('lineage_id',)),
    ('near_dup_groups', '', ('auto_top_key',)),
    ('near_dup_members', '', ('group_id',)),
    # a run belongs to one project; the member is then a primary-key probe
    ('near_dup_members', f"run_id = {_ONE_UUID} AND purpose = 'dedup'", ('run_id', 'member_id')),
    ('phone_devices', '', ('device_key',)),
    ('phone_hints', '', ('photo_key',)),
    ('phone_sync_checkpoints', '', ('device_key',)),
    ('photo_capture', '', ('photo_key',)),
    ('photo_exclusions', '', ('rule_key',)),
    ('photo_files', '', ('photo_key',)),
    ('photo_places', '', ('photo_key',)),
    ('photo_provenance', '', ('photo_key',)),
    ('photo_signals', '', ('photo_key',)),
    ('photo_state', '', ('photo_key',)),
    ('photos', '', ('photo_key',)),
    ('print_outputs', '', ('output_key',)),
    ('region_boxes', '', ('item_key',)),
    ('render_members', '', ('render_key',)),
    ('renders', '', ('render_key',)),
    ('share_link_photos', '', ('link_key',)),
    ('smart_album_overrides', '', ('photo_key',)),
    ('sum_cluster_card', f'partition_id = {_ONE_UUID}', ('partition_id', 'cluster_uid')),
    ('text_lines', '', ('photo_key',)),
    ('vector_gaps', f'space_id = {_ONE_UUID}', ('space_id', 'subject_key')),
    ('video_face_tracks', '', ('exemplar_face_key',)),
    ('video_frames', '', ('video_frame_key',)),
    ('video_object_tracks', '', ('photo_key',)),
    # the Core statements
    ('api_keys', 'revoked_at IS NULL', ('job_id',)),
    ('item_notes', '', ('item_key',)),
    ('near_dup_pending', f'claimed_by_job_id = {_ONE_UUID}', ('claimed_by_job_id',)),
    ('share_contributions', '', ('photo_key',)),
)


# Rows a shape needs before its plan means anything, rolled back after: on an empty ``api_keys`` the planner has
# nothing to choose by between ix_api_keys_job and ix_api_keys_user_live (0097); a used install holds many live
# keys of people and few of jobs.
SETUP: dict[str, tuple[str, ...]] = {
    'api_keys': (
        (
            'INSERT INTO api_keys (kind, user_key, name, prefix, secret_sha256, scopes) '
            "SELECT 'person', u.user_key, 'script', 'abcd1234', "
            "sha256(convert_to(gen_random_uuid()::text, 'UTF8')), ARRAY['library.read'] "
            'FROM users u, generate_series(1, 2000) WHERE u.is_owner'
        ),
        'ANALYZE api_keys',
    ),
}


def _array(table: str, column: str) -> str:
    kind = Base.metadata.tables[table].c[column].type
    if kind.python_type is uuid.UUID:
        return _ARRAYS['UUID']
    if kind.python_type is str:
        return _ARRAYS['TEXT']
    return _ARRAYS['BIGINT' if isinstance(kind, BigInteger) else 'INTEGER']


def _conditions(plan: str) -> list[str]:
    """Every index condition of the text plan, bitmap index scans included."""
    return [line.split('Index Cond:', 1)[1] for line in plan.splitlines() if 'Index Cond:' in line]


@pytest.fixture(scope='module')
def project(pg: Any) -> uuid.UUID:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return make_project(conn, f'kl-{uuid.uuid4().hex[:8]}')


@pytest.mark.parametrize(
    ('table', 'extra', 'columns'),
    SHAPES,
    ids=[f'{t}.{c[-1]}' + ('+' if e else '') for t, e, c in SHAPES],
)
def test_a_key_list_without_the_project_is_an_index_condition(
    pg: Any, project: uuid.UUID, table: str, extra: str, columns: tuple[str, ...]
) -> None:
    key = columns[-1]
    where = ' AND '.join(p for p in (extra, f'{key} = ANY({_array(table, key)})') if p)
    with (
        psycopg.connect(pg.conninfo('super'), autocommit=True) as conn,
        conn.transaction(force_rollback=True),
    ):
        for command in SETUP.get(table, ()):
            conn.execute(command)
        plan = plan_of(conn, f'SELECT 1 FROM {table} WHERE {where}', project=project, small=True)
    conditions = ' '.join(_conditions(plan))
    for column in columns:
        assert column in conditions, f'{table}.{column} is only a filter: {plan}'
