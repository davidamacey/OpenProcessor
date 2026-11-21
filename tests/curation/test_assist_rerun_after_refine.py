"""Re-running an assist run after a re-refine must not clobber locked labels, and an
older run's write never replaces a newer run's suggestions."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from curation.config_test_stack import ITEMS


pytest_plugins = ['curation.assist_queue']
pytestmark = pytest.mark.db

RUNS = '/assist/runs'
CLUSTER = '6f1c1d3e-0a7e-4c55-9d5e-2f0f8f2a9b11'


@pytest.fixture
def world(assist_queue: Any, stack: Any, readable_crops: None, doc_seams: Any) -> Any:
    stack.seams = doc_seams
    return stack


def _run(stack: Any) -> dict[str, Any]:
    body = {
        'target': {'kind': 'cluster', 'cluster_uid': CLUSTER},
        'actions': ['classify'],
        'dry_run': False,
    }
    with stack.client:
        started = stack.post(RUNS, **body)
        assert started.status_code == 202, started.text
        run_id = started.json()['run_id']
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            state = stack.client.get(f'/curation/projects/default{RUNS}/{run_id}').json()
            if state['status'] not in ('queued', 'running'):
                return state
            time.sleep(0.05)
    raise AssertionError('the run did not finish')


def _doc(stack: Any, crop_id: str) -> dict[str, Any]:
    """The item document with the assist answer the run wrote for it."""
    return {**stack.items.docs(ITEMS)[crop_id], 'assist': stack.seams.assist_of(crop_id)}


def test_a_rerun_after_a_refine_keeps_human_labels_and_updates_the_suggestions(world: Any) -> None:
    for i in range(5):
        world.seed(
            f'c{i}',
            cluster_uid=CLUSTER,
            class_source='item_model',
            updated_at='2026-10-01T00:00:00+00:00',
        )
    world.upstream.vlm_content = json.dumps(
        {'results': [{'img': i, 'class': 'gadget', 'confidence': 'high'} for i in (1, 2, 3)]}
    )
    first = _run(world)
    assert first['status'] == 'completed', first

    # the user labels three members
    store = world.items.store[ITEMS]
    for crop_id in ('c0', 'c1', 'c2'):
        store[crop_id].update(
            class_id=0, class_name='widget', class_source='human', class_validated=True
        )

    second = _run(world)

    assert second['status'] == 'completed', second
    for crop_id in ('c0', 'c1', 'c2'):
        doc = _doc(world, crop_id)
        assert (doc['class_name'], doc['class_source']) == ('widget', 'human')
        assert doc['assist']['run_id'] == second['run_id']
        assert doc['assist']['class_name'] == 'gadget', 'the VLM disagreement is the suggestion'
    assert second['result']['classify']['locked_suggest_only'] == 3
