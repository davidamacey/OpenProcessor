"""Live auto-label loop: the whole path against the record, the loop worker and a fake VLM.

What this proves: the routes, the worker's job-file hand-off, the budget log, the lock rule at
write time, the propagated label kind on the stored items, and rollback. It proves nothing about
label quality (the fake VLM answers by a rule, see ``docker/test/fake_vlm.py``).

The loop runs in its own project (a fresh slug per run), seeded with the harness cohorts, so the cohorts
the other live modules assert on are never touched. Roots are the three seeded candidate
clusters; seven of their members are labeled by a person (class ``box``, the class the fake VLM
answers with, so the validated-member veto does not fire) and the freeze takes some of the first
four into the test holdout.
"""

from __future__ import annotations

import time
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from ._record import cohort_crop_ids, placements
from .conftest import (
    API_PREFIX,
    all_crops,
    compose,
    create_project,
    probe_vlm_endpoint,
    run_near_duplicates,
    wait_job,
    wait_until,
)


if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = pytest.mark.live

# A deleted slug is retired for good, so each run takes a fresh one.
PROJECT = f'looplive{uuid.uuid4().hex[:6]}'
PREFIX = f'{API_PREFIX}/projects/{PROJECT}'
COHORTS = ['cnd10000', 'cnd10001', 'cnd10002']
TERMINAL = ('completed', 'cancelled', 'failed', 'interrupted', 'paused')


def _request(loop_project: dict[str, Any], **over: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        'scope': {'cluster_uids': loop_project['root_uids'], 'min_root_size': 15},
        'budget': {'max_vlm_crops': 400},
        'recursion': {'max_depth': 1, 'branching': 2, 'min_node_size': 8},
        'seed': 7,
        'dry_run': False,
    }
    body.update(over)
    return body


def _docs(cohorts: list[str] | None, api: Any) -> dict[str, dict[str, Any]]:
    """The items of the given seeded cohorts (``None``: every item of the project) as the loop
    project serves them (held out and excluded ones too), with the serving partition's placement
    of each as ``cluster_uid`` (``None`` for a member left out of every cluster) and
    ``cluster_partition_id``."""
    wanted = (
        None
        if cohorts is None
        else {crop_id for cohort in cohorts for crop_id in cohort_crop_ids(cohort, 1000)}
    )
    placed = placements(PROJECT)
    docs: dict[str, dict[str, Any]] = {}
    for crop in all_crops(api, PREFIX, include_test=True, include_excluded=True):
        if wanted is not None and crop['crop_id'] not in wanted:
            continue
        where = placed.get(crop['crop_id'], {})
        docs[crop['crop_id']] = {
            **crop,
            'cluster_uid': where.get('cluster_uid'),
            'cluster_partition_id': where.get('partition_id'),
        }
    return dict(sorted(docs.items()))


def _items(api: Any) -> dict[str, dict[str, Any]]:
    """Every item of the loop project. A root cluster of the run also holds members it took from
    other cohorts, and the loop writes those too, so a count of what the loop wrote must not stop
    at the three candidate cohorts."""
    return _docs(None, api)


def _serve_partition(api: Any) -> list[str]:
    """Cluster the project's items, serve the partition and return the uid of the cluster each
    seeded candidate cohort mostly landed in."""
    run = api.post(f'{PREFIX}/clusters/runs', json={'target': 'item'})
    assert run.status_code == 202, run.text

    def ready() -> dict[str, Any] | None:
        listed = api.get(f'{PREFIX}/clusters/partitions', params={'target': 'item'}).json()
        found = [p for p in listed['partitions'] if p['status'] in ('ready', 'failed')]
        return found[0] if found else None

    partition = wait_until(ready, timeout=300)
    assert partition is not None, 'no partition was recorded'
    assert partition['status'] == 'ready', partition
    if not partition['serving']:
        activated = api.put(
            f'{PREFIX}/clusters/activation',
            json={
                'partition_id': partition['id'],
                'expected_serving_partition_id': None,
                'expected_revision': None,
            },
        )
        assert activated.status_code == 202, activated.text

    def served() -> bool:
        docs = _docs(COHORTS, api)
        return bool(docs) and all(
            d.get('cluster_partition_id') == partition['id'] for d in docs.values()
        )

    assert wait_until(served, timeout=300), 'the partition was not served for the items'
    uids: list[str] = []
    for cohort in COHORTS:
        counts: dict[str, int] = {}
        for doc in _docs([cohort], api).values():
            if doc.get('cluster_uid'):
                counts[doc['cluster_uid']] = counts.get(doc['cluster_uid'], 0) + 1
        assert counts, f'no member of {cohort} was assigned to a cluster'
        uids.append(max(counts, key=lambda uid: counts[uid]))
    assert len(set(uids)) == len(COHORTS), uids
    return uids


@pytest.fixture(scope='module')
def loop_project(api: Any, seeded: dict[str, Any], fake_vlm: Any) -> Iterator[dict[str, Any]]:
    """A fresh project holding the seeded cohorts, with seven human labels, some of them frozen."""
    create_project(api, PROJECT, 'Loop live')
    proc = compose(
        'exec',
        '-T',
        'api',
        'python3',
        '/app/scripts/curation/seed_live_harness.py',
        '--project',
        PROJECT,
        check=False,
        timeout=900,
    )
    assert proc.returncode == 0, f'{proc.stdout}\n{proc.stderr}'
    # The endpoint registry is deployment-wide and the project needs its own activation.
    name = f'fake_{PROJECT}'
    made = api.post(
        f'{API_PREFIX}/vlm/endpoints',
        json={
            'name': name,
            'description': 'live loop test',
            'body': {'base_url': 'http://fake-vlm:8000/v1', 'model': 'fake-vlm'},
        },
    )
    assert made.status_code == 201, made.text
    active = api.post(
        f'{PREFIX}/vlm/endpoints/{name}/activate',
        json={'revision': 1, 'force': True, 'acknowledge_external': True},
    )
    assert active.status_code == 200, active.text
    probe_vlm_endpoint(api, name)
    fake_vlm.post('/__reset')  # the probe's calls are not the loop's
    root_uids = _serve_partition(api)
    classes = api.get(f'{PREFIX}/classes').json()
    person_class = next(c['class_id'] for c in classes['classes'] if c['class_name'] == 'box')

    ids = sorted(
        crop_id
        for crop_id, doc in _docs(COHORTS[:1], api).items()
        if doc['cluster_uid'] == root_uids[0]
    )
    assert len(ids) >= 15, ids
    humans = ids[:7]
    for crop_id in humans[:4]:
        r = api.put(
            f'{PREFIX}/crops/{crop_id}/label',
            json={'class_id': person_class, 'label_source': 'human'},
        )
        assert r.status_code == 200, r.text
    # The freeze takes a share of the labels that exist now; the three below are labeled
    # afterwards, so the cluster holds both locked-and-held-out and only-locked items.
    run_near_duplicates(api, PREFIX)
    frozen = api.post(f'{PREFIX}/test_holdout/freeze', json={'percent': 50})
    assert frozen.status_code == 200, frozen.text
    for crop_id in humans[4:]:
        r = api.put(
            f'{PREFIX}/crops/{crop_id}/label',
            json={'class_id': person_class, 'label_source': 'human'},
        )
        assert r.status_code == 200, r.text
    before = _items(api)
    held = [i for i in humans if before[i].get('test_holdout')]
    assert 1 <= len(held) <= 4, held
    yield {'humans': humans, 'held': held, 'before': before, 'root_uids': root_uids}
    deleted = api.delete(f'{API_PREFIX}/projects/{PROJECT}', params={'confirm': PROJECT})
    assert deleted.status_code == 202, deleted.text
    wait_until(
        lambda: all(
            p['slug'] != PROJECT for p in api.get(f'{API_PREFIX}/projects').json()['projects']
        ),
        timeout=60,
    )
    gone = api.delete(f'{API_PREFIX}/vlm/endpoints/{name}', params={'expected_revision': 1})
    assert gone.status_code == 204, gone.text


def _wait_terminal(api: Any, loop_id: str, timeout: float = 180.0) -> dict[str, Any]:
    def fetch() -> dict[str, Any]:
        resp = api.get(f'{PREFIX}/assist/loops/{loop_id}')
        assert resp.status_code == 200, resp.text
        return resp.json()

    deadline = time.monotonic() + timeout
    state = fetch()
    while state['status'] not in TERMINAL and time.monotonic() < deadline:
        time.sleep(1.0)
        state = fetch()
    return state


def _record(label: str, state: dict[str, Any]) -> None:
    """One line per loop in the run output (`-s`, or `-rP` for a passing run)."""
    vlm = state['budget']['vlm']
    print(
        f'LOOP-RECORD {label}: status={state["status"]} stop={state["stop_reason"]} '
        f'crops={vlm["crops_spent"]}/{vlm["max_crops"]} requests={vlm["requests_spent"]}/'
        f'{vlm["max_requests"]} propagated={state["totals"]["items_propagated"]} '
        f'direct={state["totals"]["items_direct"]} '
        f'review_clusters={state["totals"]["clusters_left_for_review"]} '
        f'review_items={state["totals"]["items_left_for_review"]} '
        f'skipped={state["totals"]["skipped"]}'
    )


def _assert_budget_respected(state: dict[str, Any]) -> None:
    _record(state['loop_id'], state)
    vlm = state['budget']['vlm']
    assert vlm['crops_spent'] + vlm['crops_reserved'] <= vlm['max_crops'], vlm
    assert vlm['requests_spent'] + vlm['requests_reserved'] <= vlm['max_requests'], vlm


def _assert_locked_items_untouched(
    before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]], loop: dict[str, Any]
) -> None:
    for crop_id in loop['humans']:
        for field in ('class_id', 'class_name', 'class_source', 'class_validated', 'test_holdout'):
            assert after[crop_id].get(field) == before[crop_id].get(field), (crop_id, field)
    for crop_id in loop['held']:
        assert after[crop_id]['test_holdout'] is True
    for crop_id, doc in before.items():
        if doc.get('class_validated') or doc.get('test_holdout') or doc.get('class_excluded'):
            assert after[crop_id].get('class_name') == doc.get('class_name'), crop_id
            assert after[crop_id].get('class_source') == doc.get('class_source'), crop_id


def test_a_dry_run_sizes_the_loop_and_writes_nothing(
    api: Any, loop_project: dict[str, Any], fake_vlm: Any
) -> None:
    resp = api.post(f'{PREFIX}/assist/loops', json=_request(loop_project, dry_run=True))
    assert resp.status_code == 200, resp.text
    state = resp.json()
    assert state['status'] == 'dry_run'
    assert state['loop_id'] is None
    assert state['plan']['roots'] == 3
    # The members of the three clusters, minus the seven a person labeled (and what another
    # cluster of the run took from the cohorts).
    assert 0 < state['plan']['eligible_items'] <= 58, state['plan']
    assert state['plan']['fits_budget'] is True
    assert api.get(f'{PREFIX}/assist/loops').json() == {'loops': []}
    assert _items(api) == loop_project['before']
    assert fake_vlm.get('/__stats').json()['counts'] == {}


def test_a_loop_propagates_within_budget_leaves_locks_alone_and_rolls_back(
    api: Any, loop_project: dict[str, Any], fake_vlm: Any
) -> None:
    fake_vlm.post('/__reset')
    start = api.post(f'{PREFIX}/assist/loops', json=_request(loop_project))
    assert start.status_code == 200, start.text
    loop_id = start.json()['loop_id']
    assert loop_id
    # One loop per project: a second start names the live one.
    again = api.post(f'{PREFIX}/assist/loops', json=_request(loop_project))
    assert again.status_code == 409, again.text

    state = _wait_terminal(api, loop_id)
    assert state['status'] == 'completed', state
    assert state['stop_reason'] == 'done'
    _assert_budget_respected(state)
    seen = fake_vlm.get('/__seen').json()['hashes']
    assert state['budget']['vlm']['crops_spent'] == len(seen), 'every crop asked is a crop spent'
    assert state['totals']['items_propagated'] > 0, state['totals']
    assert state['audit']['status'] == 'off'

    after = _items(api)
    propagated = {i: d for i, d in after.items() if d.get('class_source') == 'assist_propagated'}
    assert len(propagated) == state['totals']['items_propagated']
    for doc in propagated.values():
        # The record names the opinion's analyser; the loop owns its writes by their label
        # operation, which the rollback dry run below counts.
        assert doc['class_detector'] == 'assist_propagate'
        assert doc['class_detector_version'] == '1'
        assert doc['class_name'] == 'box'
        assert doc['class_validated'] is False
    _assert_locked_items_untouched(loop_project['before'], after, loop_project)

    summary = {
        n['path']: n['decision']
        for n in api.get(f'{PREFIX}/assist/loops/{loop_id}/nodes').json()['nodes']
    }
    assert len(summary) == 3, summary
    assert set(summary.values()) == {'pass'}, summary
    holders = [
        path
        for path in summary
        if set(loop_project['humans'])
        <= set(api.get(f'{PREFIX}/assist/loops/{loop_id}/nodes/{path}/members').json()['crop_ids'])
    ]
    assert len(holders) == 1, 'members list every member, locked included'

    # The audit is off, said in the record rather than left blank.
    assert state['pinned']['audit_vlm'] is None

    dry = api.post(
        f'{PREFIX}/assist/loops/{loop_id}/rollback', json={'node_paths': None, 'dry_run': True}
    )
    assert dry.status_code == 200, dry.text
    assert dry.json()['restored'] == len(propagated), dry.text
    assert dry.json()['kept_changed'] == 0
    assert _items(api) == after, 'a rollback dry run writes nothing'

    # A person edits one propagated item after the loop: the rollback keeps it.
    edited = next(iter(propagated))
    r = api.put(f'{PREFIX}/crops/{edited}/label', json={'class_id': 1, 'label_source': 'human'})
    assert r.status_code == 200, r.text
    real = api.post(
        f'{PREFIX}/assist/loops/{loop_id}/rollback', json={'node_paths': None, 'dry_run': False}
    )
    assert real.status_code == 200, real.text
    assert real.json()['restored'] == len(propagated) - 1
    assert real.json()['kept_changed'] == 1

    restored = _items(api)
    for crop_id in propagated:
        if crop_id == edited:
            assert restored[crop_id]['class_source'] == 'human'
            continue
        assert restored[crop_id].get('class_source') != 'assist_propagated'
        was = loop_project['before'][crop_id]
        for field in ('class_id', 'class_name', 'class_source', 'class_validated'):
            assert restored[crop_id].get(field) == was.get(field), (crop_id, field)
    _assert_locked_items_untouched(loop_project['before'], restored, loop_project)
    nothing = api.post(
        f'{PREFIX}/assist/loops/{loop_id}/rollback', json={'node_paths': None, 'dry_run': True}
    )
    # "A second rollback finds nothing" (docs/design/curation_api_contract.md, assist loops): the
    # item a person changed no longer carries the loop's tag, so it is not matched either.
    assert nothing.json()['restored'] == 0
    assert nothing.json()['kept_changed'] == 0
    assert nothing.json()['matched'] == 0


def _review_page(api: Any, loop_id: str, queue: str, limit: int = 50) -> dict[str, Any]:
    resp = api.get(
        f'{PREFIX}/assist/loops/{loop_id}/review', params={'queue': queue, 'limit': limit}
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _decision(item: dict[str, Any], queue: str, decision: str, name: str | None = None) -> dict:
    return {
        'item_id': item['crop_id'],
        'queue': queue,
        'decision': decision,
        'class_name': name,
        'served_at': item['served_at'],
        'active_ms': 2500,
    }


def test_a_review_round_labels_what_a_person_accepts_and_measures_the_loop(
    api: Any, loop_project: dict[str, Any], fake_vlm: Any
) -> None:
    fake_vlm.post('/__reset')
    start = api.post(f'{PREFIX}/assist/loops', json=_request(loop_project, seed=21))
    assert start.status_code == 200, start.text
    loop_id = start.json()['loop_id']
    state = _wait_terminal(api, loop_id)
    assert state['status'] == 'completed', state
    labelled = state['totals']['items_propagated'] + state['totals']['items_direct']
    assert labelled > 0

    verify = _review_page(api, loop_id, 'verify')
    blind = _review_page(api, loop_id, 'blind_audit')
    assert verify['items']
    assert blind['items']
    assert {i['proposed_class_name'] for i in verify['items']} == {'box'}
    assert {i['proposed_class_name'] for i in blind['items']} == {None}, (
        'the blind audit shows none'
    )
    assert verify['pending']['verify'] > 0
    assert blind['pending']['blind_audit'] > 0
    assert all(i['served_at'] and i['thumbnail_url'] for i in verify['items'] + blind['items'])

    accepted, rejected, skipped = verify['items'][:3], verify['items'][3], verify['items'][4]
    owned = blind['items'][0]
    body = {
        'decisions': [
            *(_decision(i, 'verify', 'accept') for i in accepted),
            _decision(rejected, 'verify', 'reject'),
            _decision(skipped, 'verify', 'skip'),
            _decision(owned, 'blind_audit', 'correct', 'box'),
        ]
    }
    resp = api.post(f'{PREFIX}/assist/loops/{loop_id}/review', json=body)
    assert resp.status_code == 200, resp.text
    answer = resp.json()
    op_id = answer['op_id']
    assert op_id, 'the accepted items are one label operation'
    assert answer['recorded'] + answer['refused'] == len(body['decisions']), answer
    by_item = {r['item_id']: r for r in answer['results']}
    for item in accepted:
        assert by_item[item['crop_id']]['status'] in ('recorded', 'refused'), by_item
    recorded = [i for i in accepted if by_item[i['crop_id']]['status'] == 'recorded']
    assert recorded, answer
    after = _items(api)
    for item in recorded:
        assert after[item['crop_id']]['class_source'] == 'human', 'a person accepted it'
        assert after[item['crop_id']]['class_name'] == 'box'
    assert after[rejected['crop_id']].get('class_source') != 'human', 'a reject labels nothing'
    assert after[skipped['crop_id']].get('class_source') != 'human'

    # The same batch again answers the stored decisions and writes nothing.
    again = api.post(f'{PREFIX}/assist/loops/{loop_id}/review', json=body).json()
    assert again['op_id'] is None
    assert again['repeated'] == answer['recorded']
    # An item a person now owns is refused in the other queue, never overwritten.
    other = _decision(recorded[0], 'blind_audit', 'correct', 'box')
    locked = api.post(f'{PREFIX}/assist/loops/{loop_id}/review', json={'decisions': [other]})
    assert locked.json()['results'][0]['reason'] == 'item_locked', locked.text

    metrics = api.get(f'{PREFIX}/assist/loops/{loop_id}/metrics')
    assert metrics.status_code == 200, metrics.text
    got = metrics.json()
    assert got['items_labeled'] == labelled
    assert got['reviewed_items'] == answer['recorded']
    blind_taken = by_item[owned['crop_id']]['status'] == 'recorded'
    assert (got['precision_vs_human'] is not None) == blind_taken
    assert got['review_minutes_per_100_labels'] is not None
    print(f'LOOP-METRICS {loop_id}: {got}')

    # Undo the review and the loop so the next tests start from the seeded labels.
    # The default is a dry run (counts only); the real undo is a job, finished before the rollback.
    undo = api.post(f'{PREFIX}/label_ops/{op_id}/undo', json={'dry_run': False})
    assert undo.status_code == 202, undo.text
    assert wait_job(api, undo.json()['job_id'], prefix=PREFIX)['status'] == 'completed'
    done = api.post(
        f'{PREFIX}/assist/loops/{loop_id}/rollback', json={'node_paths': None, 'dry_run': False}
    )
    assert done.status_code == 200, done.text


def test_a_cluster_that_fails_the_gate_is_split_then_left_for_review(
    api: Any, loop_project: dict[str, Any], fake_vlm: Any
) -> None:
    fake_vlm.post('/__reset')
    fake_vlm.post('/__control', json={'class_cycle': ['box', 'box', 'box', 'envelope']})
    before = _items(api)
    start = api.post(f'{PREFIX}/assist/loops', json=_request(loop_project, seed=11))
    assert start.status_code == 200, start.text
    loop_id = start.json()['loop_id']
    state = _wait_terminal(api, loop_id)
    assert state['status'] == 'completed', state
    _assert_budget_respected(state)

    nodes = api.get(f'{PREFIX}/assist/loops/{loop_id}/nodes').json()['nodes']
    decisions = {n['decision'] for n in nodes}
    assert 'split' in decisions, decisions
    assert decisions & {'review_leaf', 'review_small'}, decisions
    roots = {n['path']: n['decision'] for n in nodes if n['level'] == 0}
    assert len(roots) == 3, roots
    assert 'pass' not in roots.values(), roots
    assert state['totals']['clusters_left_for_review'] > 0
    assert state['totals']['items_left_for_review'] > 0
    after = _items(api)
    written = [d for d in after.values() if d.get('class_source') == 'assist_propagated']
    assert len(written) == state['totals']['items_propagated']
    _assert_locked_items_untouched(before, after, loop_project)
    # A review leaf lists its members for a person.
    leaf = next(n for n in nodes if n['decision'] in ('review_leaf', 'review_small'))
    members = api.get(f'{PREFIX}/assist/loops/{loop_id}/nodes/{leaf["path"]}/members').json()
    assert members['crop_ids']
    fake_vlm.post('/__reset')


def test_the_budget_is_a_hard_cap(api: Any, loop_project: dict[str, Any], fake_vlm: Any) -> None:
    fake_vlm.post('/__reset')
    # on_budget 'complete' leaves the nodes the budget cannot cover unvisited and ends the loop;
    # the default, 'pause', is the next test.
    start = api.post(
        f'{PREFIX}/assist/loops',
        json=_request(loop_project, seed=13, budget={'max_vlm_crops': 40}, on_budget='complete'),
    )
    assert start.status_code == 200, start.text
    state = _wait_terminal(api, start.json()['loop_id'])
    assert state['status'] == 'completed', state
    assert state['stop_reason'] == 'budget_crops', state['stop_reason']
    _assert_budget_respected(state)
    assert 0 < state['budget']['vlm']['crops_spent'] <= 40
    assert len(fake_vlm.get('/__seen').json()['hashes']) <= 40


def test_a_reached_budget_pauses_the_loop_by_default(
    api: Any, loop_project: dict[str, Any], fake_vlm: Any
) -> None:
    fake_vlm.post('/__reset')
    start = api.post(
        f'{PREFIX}/assist/loops',
        json=_request(loop_project, seed=13, budget={'max_vlm_crops': 40}),
    )
    assert start.status_code == 200, start.text
    loop_id = start.json()['loop_id']
    state = _wait_terminal(api, loop_id)
    assert state['status'] == 'paused', state
    assert state['pause_reason'] == 'budget', state
    _assert_budget_respected(state)
    assert 0 < state['budget']['vlm']['crops_spent'] <= 40
    cancelled = api.post(f'{PREFIX}/assist/loops/{loop_id}/cancel')
    assert cancelled.status_code == 200, cancelled.text
    assert _wait_terminal(api, loop_id)['status'] == 'cancelled'
