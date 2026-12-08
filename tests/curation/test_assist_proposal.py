"""Cluster proposals from an assist run: votes, the agreement gate, the scope
check after a re-refine, and the explicit apply (the only path to labels)."""

from __future__ import annotations

import time
from typing import Any

import pytest

from curation.config_test_stack import ITEMS
from src.services.curation.assist.proposal import ClassAnswer, compute_proposal


pytest_plugins = ['curation.assist_queue']

REGISTRY = frozenset({'widget', 'gadget'})


def _answers(*names: str | None, **kw: Any) -> list[ClassAnswer]:
    return [ClassAnswer(class_name=n, **kw) for n in names]


def test_the_top_class_is_proposed_when_enough_answers_agree() -> None:
    p = compute_proposal(
        _answers('widget', 'widget', 'widget', 'gadget'), min_agreement=0.6, registry_names=REGISTRY
    )
    assert (p.class_name, p.in_registry, p.passes_gate) == ('widget', True, True)
    assert (p.answered, p.agreement) == (4, 0.75)
    assert [(d.class_name, d.votes) for d in p.distribution] == [('widget', 3), ('gadget', 1)]


def test_below_the_agreement_floor_no_class_is_proposed_but_the_votes_are_shown() -> None:
    p = compute_proposal(
        _answers('widget', 'widget', 'gadget', 'gadget'), min_agreement=0.6, registry_names=REGISTRY
    )
    assert (p.class_name, p.passes_gate) == (None, False)
    assert p.agreement == 0.5
    assert len(p.distribution) == 2


def test_fewer_than_three_answers_never_pass_however_unanimous() -> None:
    p = compute_proposal(_answers('widget', 'widget'), min_agreement=0.5, registry_names=REGISTRY)
    assert (p.answered, p.agreement, p.passes_gate, p.class_name) == (2, 1.0, False, None)


def test_a_class_outside_the_registry_is_proposed_but_flagged() -> None:
    p = compute_proposal(
        _answers('spoiler', 'spoiler', 'spoiler'), min_agreement=0.6, registry_names=REGISTRY
    )
    assert (p.class_name, p.in_registry) == ('spoiler', False)


def test_new_class_proposals_count_by_name_and_are_not_votes() -> None:
    answers = [
        *_answers('widget', 'widget', 'widget'),
        ClassAnswer(class_name=None, proposed='rear_wing'),
        ClassAnswer(class_name=None, proposed='rear_wing'),
        ClassAnswer(class_name=None, proposed='bumper'),
    ]
    p = compute_proposal(answers, min_agreement=0.6, registry_names=REGISTRY)
    assert [(n.name, n.votes) for n in p.new_class_proposals] == [('rear_wing', 2), ('bumper', 1)]
    assert p.answered == 6
    assert p.agreement == 0.5
    assert p.class_name is None


def test_no_answers_is_an_empty_proposal() -> None:
    p = compute_proposal([], min_agreement=0.6, registry_names=REGISTRY)
    assert (p.answered, p.agreement, p.passes_gate, p.distribution) == (0, 0.0, False, [])


def test_attribute_summary_counts_values_per_key() -> None:
    answers = [
        ClassAnswer(class_name='widget', attributes={'make': 'acme', 'colour': 'red'}),
        ClassAnswer(class_name='widget', attributes={'make': 'acme'}),
        ClassAnswer(class_name='widget', attributes={'make': 'borealis'}),
    ]
    p = compute_proposal(answers, min_agreement=0.6, registry_names=REGISTRY)
    by_key = {s.key: s for s in p.attribute_summary}
    assert [(v.value, v.count) for v in by_key['make'].values] == [('acme', 2), ('borealis', 1)]
    assert by_key['make'].answered == 3
    assert by_key['colour'].answered == 1


# ---- the run, the scope check and apply -------------------------------------------

RUNS = '/assist/runs'
CLUSTER = '6f1c1d3e-0a7e-4c55-9d5e-2f0f8f2a9b11'
OTHER = '0c9a9f5e-3b7d-4a6f-8f0e-5d1b2c3d4e5f'


@pytest.fixture
def world(assist_queue: Any, stack: Any, readable_crops: None, doc_seams: Any) -> Any:
    stack.seams = doc_seams
    return stack


def _seed(stack: Any, crop_id: str, **doc: Any) -> None:
    defaults = {
        'cluster_uid': CLUSTER,
        'class_source': 'item_model',
        'updated_at': '2026-10-01T00:00:00+00:00',
    }
    stack.seed(crop_id, **{**defaults, **doc})


def _wait(stack: Any, run_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        state = stack.client.get(f'/curation/projects/default{RUNS}/{run_id}').json()
        if state['status'] not in ('queued', 'running'):
            return state
        time.sleep(0.05)
    raise AssertionError('the run did not finish')


def _reply(*names: str) -> str:
    import json

    return json.dumps(
        {'results': [{'img': i, 'class': n, 'confidence': 'high'} for i, n in enumerate(names, 1)]}
    )


def _run_cluster(stack: Any, **body: Any) -> dict[str, Any]:
    payload = {
        'target': {'kind': 'cluster', 'cluster_uid': CLUSTER},
        'actions': ['classify'],
        'dry_run': False,
        **body,
    }
    with stack.client:
        started = stack.post(RUNS, **payload)
        assert started.status_code == 202, started.text
        return _wait(stack, started.json()['run_id'])


def _doc(stack: Any, crop_id: str) -> dict[str, Any]:
    return dict(stack.items.docs(ITEMS)[crop_id])


@pytest.mark.db
def test_the_run_result_carries_the_proposal(world: Any) -> None:
    for i in range(3):
        _seed(world, f'c{i}')
    world.upstream.vlm_content = _reply('gadget', 'gadget', 'gadget')

    state = _run_cluster(world)

    proposal = state['result']['proposal']
    assert (proposal['class_name'], proposal['in_registry'], proposal['passes_gate']) == (
        'gadget',
        True,
        True,
    )
    assert proposal['answered'] == 3
    assert state['scope_now'] == {'count': 3, 'overlap': 3, 'jaccard': 1.0, 'changed': False}


@pytest.mark.db
def test_a_re_refine_marks_the_proposal_stale_with_the_overlap(world: Any) -> None:
    for i in range(3):
        _seed(world, f'c{i}')
    world.upstream.vlm_content = _reply('gadget', 'gadget', 'gadget')
    state = _run_cluster(world, target={'kind': 'cluster', 'cluster_uid': CLUSTER})

    # the partition changed: one member leaves the cluster, another joins it
    docs = world.items.store[ITEMS]
    docs['c2']['cluster_uid'] = OTHER
    _seed(world, 'newcomer')

    now = world.client.get(f'/curation/projects/default{RUNS}/{state["run_id"]}').json()
    assert now['scope_now']['changed'] is True
    assert (now['scope_now']['overlap'], now['scope_now']['count']) == (2, 3)
    assert now['scope_now']['jaccard'] == pytest.approx(0.5)


@pytest.mark.db
def test_a_selection_with_a_context_proposes_for_that_cluster(world: Any) -> None:
    for i in range(3):
        _seed(world, f'a{i}')
    _seed(world, 'b0', cluster_uid=OTHER)
    world.upstream.vlm_content = _reply('gadget', 'gadget', 'gadget')
    with world.client:
        started = world.post(
            RUNS,
            target={
                'kind': 'crops',
                'crop_ids': ['a0', 'a1', 'a2'],
                'context': {'cluster_uid': CLUSTER},
            },
            actions=['classify'],
            dry_run=False,
        )
        state = _wait(world, started.json()['run_id'])
    assert state['scope_now']['count'] == 3, 'the context cluster, not the selection'

    listed = world.client.get(
        f'/curation/projects/default{RUNS}',
        params={'cluster_uid': CLUSTER},
    ).json()
    assert [r['run_id'] for r in listed['runs']] == [state['run_id']]
    other = world.client.get(
        f'/curation/projects/default{RUNS}',
        params={'cluster_uid': OTHER},
    ).json()
    assert other['runs'] == []
