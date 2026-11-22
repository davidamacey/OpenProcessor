"""``GET /crops/{id}`` and ``GET /crops`` serve the provenance rows of the record (lane FX-WR).

Seeded through the record's tables (analysers, opinions, detections, claims, the serving cluster
partition) and read through the routes, so a field the wire names is checked against the rows that
hold it, not against a stand-in. Run by the wave (needs PostgreSQL).
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import Any

import psycopg
import pytest
from _curation_app import SCOPED, mount_curation_routers
from _research_seed import add_cluster, make_identity, make_partition, primary_field
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.db._review_seed import seed_items


pytest_plugins = ['_records_world']
pytestmark = pytest.mark.db

IMPORTED_AT = dt.datetime(2026, 4, 5, 6, 7, 8, tzinfo=dt.UTC)
SPECS: dict[str, dict[str, Any]] = {
    'human': {'needs_new_class': True},
    'machine': {},
    'audited': {'audit_sample': True, 'audit_outcome': 'agree'},
    'placed': {},
    'moved': {},
    'elsewhere': {},
    'opened': {},
    'scored': {},
    'plain': {},
    'embedded': {},
    'unselected': {},
    'broken': {},
    'imported': {},
    'drawn': {},
}


def _analyser(conn: Any, kind: str, name: str, version: str, ref: dict[str, Any]) -> int:
    return int(
        conn.execute(
            'INSERT INTO analysers (kind, name, version, config_sha256, config_ref) '
            'VALUES (%s, %s, %s, %s, %s) RETURNING analyser_id',
            (kind, name, version, uuid.uuid4().hex, json.dumps(ref)),
        ).fetchone()[0]
    )


def _claim(
    conn: Any, project: uuid.UUID, keys: tuple[int, int, uuid.UUID], kind: str, **kw: Any
) -> int:
    _, photo_key, crop = keys
    return int(
        conn.execute(
            'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
            'subject_crop_id, subject_bbox, subject_frame, payload) '
            "VALUES (%s, %s, 'api', %s, 'item', %s, %s, '{0.1,0.1,0.5,0.5}'::real[], 1, %s) "
            'RETURNING claim_id',
            (project, kw.get('actor_kind', 'human'), kind, photo_key, crop, json.dumps(kw['p'])),
        ).fetchone()[0]
    )


def _seed(
    conn: Any, project: uuid.UUID, crops: dict[str, uuid.UUID], imported: uuid.UUID
) -> dict[str, uuid.UUID]:
    rows = conn.execute(
        'SELECT crop_id, item_key, photo_key FROM items WHERE project_id = %s', (project,)
    ).fetchall()
    by_crop = {r[0]: (r[1], r[2], r[0]) for r in rows}
    key = {name: by_crop[crop] for name, crop in crops.items()}
    vlm = _analyser(
        conn, 'vlm', 'qwen-vl', '1', {'prompt_pack': 'plates@3', 'vlm_endpoint': 'local@2'}
    )
    conn.execute(
        'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, outcome) '
        "VALUES (%s, %s, 'vlm', %s, 'matched')",
        (key['machine'][0], project, vlm),
    )
    conn.execute(
        'UPDATE item_state SET class_opinion_source = %s WHERE item_key = %s',
        ('vlm', key['machine'][0]),
    )
    # a person's class: the claim carries the labeler and the profile
    decided = _claim(
        conn,
        project,
        key['human'],
        'class_set',
        p={'labeler': 'human', 'profile': {'detector': 'human_label', 'detector_version': '2'}},
    )
    conn.execute(
        'UPDATE item_state SET class_claim_id = %s WHERE item_key = %s', (decided, key['human'][0])
    )
    # two flags, the newer one withdrawn: the older live note is the item's
    _claim(conn, project, key['human'], 'needs_new_class', p={'note': 'a gizmo'})
    newest = _claim(conn, project, key['human'], 'needs_new_class', p={'note': 'withdrawn'})
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, withdraws_claim_id) '
        "VALUES (%s, 'human', 'api', 'withdraw', 'claim', %s)",
        (project, newest),
    )
    _claim(
        conn,
        project,
        key['audited'],
        'audit_sampled',
        p={'batch_id': 'audit-1', 'label_name': 'truck', 'label_source': 'vlm'},
    )
    sam = _analyser(conn, 'open_vocab', 'street', '4', {})
    conn.execute(
        'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name, '
        "prompt) VALUES (%s, %s, %s, %s, '{0,0,1,1}', 'car', 'a red car')",
        (project, key['opened'][1], key['opened'][0], sam),
    )
    probe = _analyser(conn, 'probe', 'probe', 'probe-v7', {})
    scorer = _analyser(conn, 'score', 'mistakenness', 'v1', {})
    conn.execute(
        'INSERT INTO probe_predictions (item_key, project_id, analyser_id, class_name, confidence) '
        "VALUES (%s, %s, %s, 'bus', 0.9)",
        (key['scored'][0], project, probe),
    )
    conn.execute(
        'INSERT INTO item_scores (item_key, project_id, kind, analyser_id, score) '
        "VALUES (%s, %s, 'mistakenness', %s, 0.6)",
        (key['scored'][0], project, scorer),
    )
    _seed_import_and_vectors(conn, project, key, imported)
    return _serve_partition(conn, project, key)


def _seed_import_and_vectors(
    conn: Any, project: uuid.UUID, key: dict[str, tuple[int, int, uuid.UUID]], imported: uuid.UUID
) -> None:
    # a machine class: the registry names it, the VLM opinion decided it
    conn.execute(
        'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 1)', (project,)
    )
    conn.execute(
        'INSERT INTO project_classes (project_id, class_id, name, name_key) '
        "VALUES (%s, 0, 'car', 'car')",
        (project,),
    )
    conn.execute('UPDATE item_state SET class_id = 0 WHERE item_key = %s', (key['machine'][0],))
    # an import, and the claim by which it drew one item with no parent; a person's identical claim
    # and an import's claim without the flag say nothing
    conn.execute(
        'UPDATE item_state SET import_ids = ARRAY[%s]::uuid[] WHERE item_key = ANY(%s)',
        (imported, [key['imported'][0], key['drawn'][0]]),
    )
    conn.execute(
        'INSERT INTO dataset_imports (id, project_id, source_key, format, mapping, options, '
        "created_at) VALUES (%s, %s, 'src', 'coco', '{}', '{}', %s)",
        (imported, project, IMPORTED_AT),
    )
    _claim(
        conn,
        project,
        key['drawn'],
        'item_drawn',
        actor_kind='import',
        p={'standalone_region': True},
    )
    _claim(conn, project, key['imported'], 'item_drawn', actor_kind='import', p={})
    _claim(conn, project, key['imported'], 'item_drawn', p={'standalone_region': True})
    # vectors: one embedded, one left out by the ingest policy, one that failed, one stale gap
    # on an embedded item; the rest are deferred
    space_id, table, dim = conn.execute(
        "SELECT id, vector_table, dim FROM embedding_spaces WHERE project_id = %s AND target = 'item' "
        "AND role = 'primary'",
        (project,),
    ).fetchone()
    for name in ('embedded',):
        conn.execute(
            f'INSERT INTO {table} (subject_key, project_id, input_rev, embedding) '
            f'VALUES (%s, %s, 0, array_fill(0.5::real, ARRAY[{dim}])::halfvec({dim}))',
            (key[name][0], project),
        )
    for name, reason in (
        ('unselected', 'not_selected'),
        ('broken', 'failed'),
        ('embedded', 'failed'),
    ):
        conn.execute(
            'INSERT INTO vector_gaps (space_id, project_id, subject_key, reason) '
            'VALUES (%s, %s, %s, %s)',
            (space_id, project, key[name][0], reason),
        )


def _serve_partition(
    conn: Any, project: uuid.UUID, key: dict[str, tuple[int, int, uuid.UUID]]
) -> dict[str, uuid.UUID]:
    serving = make_partition(conn, project)
    other = make_partition(conn, project)
    here, moved_to = make_identity(conn, project), make_identity(conn, project)
    add_cluster(conn, serving, here, 3)
    add_cluster(conn, serving, moved_to, 8)
    conn.execute(
        'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
        "state, score, margin) VALUES (%s, %s, %s, %s, 'assigned', 0.8, 0.1)",
        (serving, project, key['placed'][0], here),
    )
    conn.execute(
        'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
        "state) VALUES (%s, %s, %s, NULL, 'unassigned')",
        (serving, project, key['plain'][0]),
    )
    conn.execute(
        "UPDATE cluster_partitions SET status = 'ready' WHERE id IN (%s, %s)", (serving, other)
    )
    conn.execute(
        'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
        "serving_partition_id, updated_by) VALUES (%s, 'item', 'class', %s, %s, 'test')",
        (project, primary_field(conn, project), serving),
    )
    conn.execute(
        'UPDATE item_state SET moved_partition_id = %s, moved_cluster_uid = %s WHERE item_key = %s',
        (serving, moved_to, key['moved'][0]),
    )
    # a move into a partition that no longer serves shows nothing: the membership says none either
    conn.execute(
        'UPDATE item_state SET moved_partition_id = %s, moved_cluster_uid = %s WHERE item_key = %s',
        (other, here, key['elsewhere'][0]),
    )
    return {'serving': serving, 'here': here, 'moved_to': moved_to}


@pytest.fixture
def served(world, pg_env):
    from unittest.mock import AsyncMock

    from src.core.dependencies import get_opensearch
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    fake = AsyncMock()
    app = mount_curation_routers(FastAPI(), curation_router)
    app.dependency_overrides[get_opensearch] = lambda: fake
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    crops = seed_items(world, SPECS)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        ids = _seed(conn, world, crops, uuid.uuid4())
    with TestClient(app) as client:

        def detail(name: str) -> dict[str, Any]:
            resp = client.get(f'{SCOPED}/crops/{crops[name].hex}')
            assert resp.status_code == 200, resp.text
            body: dict[str, Any] = resp.json()
            return body

        yield detail, client, crops, ids


def test_a_class_a_person_set_serves_its_labeler_profile_and_the_live_flag_note(served) -> None:
    detail = served[0]
    item = detail('human')
    assert (item['class_labeler'], item['class_detector']) == ('human', 'human_label')
    assert item['class_detector_version'] == '2'
    assert item['needs_new_class_note'] == 'a gizmo'


def test_a_machine_class_and_its_vlm_answer_serve_model_pack_and_endpoint(served) -> None:
    item = served[0]('machine')
    assert (item['vlm_model'], item['vlm_prompt_pack']) == ('qwen-vl', 'plates@3')
    assert item['vlm_endpoint'] == 'local@2'
    assert (item['class_detector'], item['class_detector_version']) == ('qwen-vl', '1')


def test_an_audited_item_serves_its_draw(served) -> None:
    item = served[0]('audited')
    assert item['audit_batch_id'] == 'audit-1'
    assert (item['audit_label_name'], item['audit_label_source']) == ('truck', 'vlm')
    assert item['audit_sampled_at'] is not None


def test_an_open_vocabulary_object_serves_its_set_and_revision(served) -> None:
    item = served[0]('opened')
    assert (item['open_vocab_set'], item['open_vocab_revision']) == ('street', 4)
    assert item['source_prompt'] == 'a red car'


def test_a_scored_item_serves_the_probe_and_scorer_versions(served) -> None:
    item = served[0]('scored')
    assert item['probe_model_version'] == 'probe-v7'
    assert (item['mistakenness_method'], item['mistakenness_version']) == ('mistakenness', 'v1')


def test_an_item_serves_its_place_in_the_serving_partition(served) -> None:
    detail, _, _, ids = served
    placed = detail('placed')['cluster']
    assert placed == {
        'uid': str(ids['here']),
        'partition_id': str(ids['serving']),
        'state': 'assigned',
        'score': pytest.approx(0.8),
        'margin': pytest.approx(0.1),
        'display_no': 3,
    }
    assert detail('plain')['cluster']['uid'] is None
    assert detail('plain')['cluster']['state'] == 'unassigned'


def test_a_move_shows_while_its_partition_serves_and_not_after(served) -> None:
    detail, _, _, ids = served
    moved = detail('moved')['cluster']
    assert moved['uid'] == str(ids['moved_to'])
    assert (moved['display_no'], moved['state']) == (8, 'assigned')
    assert detail('elsewhere')['cluster'] is None
    assert detail('machine')['cluster'] is None


def test_the_list_serves_the_same_fields_for_the_whole_page(served) -> None:
    _, client, crops, _ = served
    resp = client.get(f'{SCOPED}/crops', params={'limit': 100})
    assert resp.status_code == 200, resp.text
    by_id = {c['crop_id']: c for c in resp.json()['crops']}
    assert by_id[crops['placed'].hex]['cluster']['display_no'] == 3
    assert by_id[crops['machine'].hex]['vlm_endpoint'] == 'local@2'
    assert by_id[crops['human'].hex]['class_labeler'] == 'human'
    assert by_id[crops['opened'].hex]['open_vocab_set'] == 'street'


def test_an_item_serves_its_embedding_state_in_each_item_space(served) -> None:
    detail, _, _, _ = served
    states = {name: detail(name)['embedding_states'] for name in SPECS}
    [space] = {k for v in states.values() for k in v}
    got = {name: v[space] for name, v in states.items()}
    assert got['embedded'] == 'embedded'  # the vector wins over a stale gap
    assert got['unselected'] == 'not_selected'
    assert got['broken'] == 'failed'
    assert got['plain'] == 'deferred'


def test_an_imported_item_serves_when_its_import_ran_and_whether_it_has_no_parent(served) -> None:
    detail, _, _, _ = served
    assert dt.datetime.fromisoformat(detail('imported')['imported_at']) == IMPORTED_AT
    assert detail('imported')['import_standalone_region'] is False
    assert detail('drawn')['import_standalone_region'] is True
    assert detail('plain')['imported_at'] is None
    assert detail('plain')['import_standalone_region'] is False


def test_a_machine_class_serves_when_its_opinion_was_made(served, pg_env, world) -> None:
    detail, _, crops, _ = served
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        found = conn.execute(
            'SELECT o.created_at FROM class_opinions o JOIN items i USING (item_key) '
            'WHERE i.crop_id = %s AND i.project_id = %s',
            (crops['machine'], world),
        ).fetchone()
    assert found is not None
    made = found[0]
    assert dt.datetime.fromisoformat(detail('machine')['class_labeled_at']) == made


def test_the_list_serves_the_same_import_and_vector_fields(served) -> None:
    _, client, crops, _ = served
    resp = client.get(f'{SCOPED}/crops', params={'limit': 100})
    assert resp.status_code == 200, resp.text
    by_id = {c['crop_id']: c for c in resp.json()['crops']}
    assert by_id[crops['drawn'].hex]['import_standalone_region'] is True
    assert dt.datetime.fromisoformat(by_id[crops['imported'].hex]['imported_at']) == IMPORTED_AT
    assert list(by_id[crops['broken'].hex]['embedding_states'].values()) == ['failed']
