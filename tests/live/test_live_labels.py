"""Live cohort-(a) scenarios: the item label/move/exclude write paths.

Every test here drives a real HTTP endpoint against the harness API and
then asserts on what actually landed in the record (the item as served, its
history, its placement) — never on the endpoint's own response alone, which
is what makes these different from the offline router tests.

Cohort: ``cls1_*`` (classifier-sourced, never human-validated), chosen so these
writes can never collide with the human-validated holdout cohort the
class-merge scenarios freeze.
"""

from __future__ import annotations

import concurrent.futures
from typing import Any

import pytest

from ._record import cohort_crop_ids, history, item_doc, newest_claim_payload, placement
from .conftest import CLASS_NAMES, wait_job


pytestmark = pytest.mark.live


@pytest.fixture(scope='module')
def label_cohort() -> list[str]:
    ids = cohort_crop_ids('cls1', 40)
    assert len(ids) >= 30, f'expected the seeded cls1 cohort, got {len(ids)} ids'
    return ids


def test_single_label_writes_class_and_grows_history(
    api_client: Any, label_cohort: list[str], class_ids: dict[str, int]
) -> None:
    crate = class_ids[CLASS_NAMES[3]]
    crop_id = label_cohort[0]
    before = item_doc(api_client, crop_id)
    placed = placement(crop_id)
    assert placed['cluster_uid'], 'the seed partition places the cohort'
    history_before = history(api_client, crop_id)

    resp = api_client.put(
        f'/crops/{crop_id}/label', json={'class_id': crate, 'label_source': 'human'}
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()['class_name'] == CLASS_NAMES[3]

    after = item_doc(api_client, crop_id)
    assert before['class_id'] != crate
    assert after['class_id'] == crate
    assert after['class_name'] == CLASS_NAMES[3]
    assert after['class_validated'] is True
    assert after['class_source'] == 'human'
    # Placement belongs to clustering: a label never moves the item.
    assert placement(crop_id) == placed
    # The history is the item's claims: the earlier ones stay, one more is added, and it names the
    # class written and who wrote it.
    history_after = history(api_client, crop_id)
    assert len(history_after) == len(history_before) + 1, history_after
    assert history_after[:-1] == history_before
    assert history_after[-1]['class_id'] == crate
    assert history_after[-1]['writer'] == 'human:label_crop'


def test_second_label_appends_another_history_entry(
    api_client: Any, label_cohort: list[str], class_ids: dict[str, int]
) -> None:
    crop_id = label_cohort[0]
    before = history(api_client, crop_id)
    pallet = class_ids[CLASS_NAMES[4]]
    api_client.put(f'/crops/{crop_id}/label', json={'class_id': pallet}).raise_for_status()
    after = item_doc(api_client, crop_id)
    assert after['class_id'] == pallet
    entries = history(api_client, crop_id)
    assert len(entries) == len(before) + 1
    assert entries[-1]['class_id'] == pallet
    # the class the first label wrote is still in the history
    assert entries[-2]['class_id'] == class_ids[CLASS_NAMES[3]]


def test_unknown_class_is_rejected_and_leaves_the_doc_untouched(
    api_client: Any, label_cohort: list[str]
) -> None:
    crop_id = label_cohort[1]
    doc_before = item_doc(api_client, crop_id)
    history_before = history(api_client, crop_id)

    resp = api_client.put(f'/crops/{crop_id}/label', json={'class_id': 9999})
    assert resp.status_code == 400, resp.text
    assert 'unknown class_id' in resp.text

    # nothing was written: the item, with its updated_at, and its history are as they were
    assert item_doc(api_client, crop_id) == doc_before
    assert history(api_client, crop_id) == history_before


def test_batch_label_updates_every_crop(
    api_client: Any, label_cohort: list[str], class_ids: dict[str, int]
) -> None:
    batch = label_cohort[2:8]
    drum = class_ids[CLASS_NAMES[5]]
    placed = {c: placement(c) for c in batch}
    resp = api_client.put('/crops/batch_label', json={'crop_ids': batch, 'class_id': drum})
    # A recorded label operation runs as a queued job: 202 with the op and the job.
    assert resp.status_code == 202, resp.text
    job = wait_job(api_client, resp.json()['job_id'])
    assert job['status'] == 'completed', job
    body = job['result']
    assert body['updated'] == len(batch), body
    assert body['conflicts'] == 0, body

    for crop_id in batch:
        src = item_doc(api_client, crop_id)
        assert src['class_id'] == drum
        assert src['class_name'] == CLASS_NAMES[5]
        assert src['class_validated'] is True
        assert placement(crop_id) == placed[crop_id]


def test_undo_restores_the_class_provenance(
    api_client: Any, label_cohort: list[str], class_ids: dict[str, int]
) -> None:
    crop_id = label_cohort[2]
    placed = placement(crop_id)
    resp = api_client.post(f'/crops/{crop_id}/label/undo')
    assert resp.status_code == 200, resp.text

    # Undo restores the state before the most recent human write -- here the
    # seeded classifier opinion, unvalidated -- not a blank item. A machine class is a
    # ``class_opinions`` row, shown under the classifier's name; only a person's or an import's
    # claim carries a ``label_source``.
    src = item_doc(api_client, crop_id)
    assert src['class_validated'] is False
    assert src['class_source'] == 'seed_classifier_model'
    assert src['label_source'] == ''
    # The first 16 seeded cls1 rows are the class-2 minority.
    assert src['class_id'] == class_ids[CLASS_NAMES[2]]
    assert placement(crop_id) == placed


def test_review_dismiss_is_recorded(api_client: Any, label_cohort: list[str]) -> None:
    crop_id = label_cohort[9]
    resp = api_client.post(f'/crops/{crop_id}/review_dismiss')
    assert resp.status_code == 200, resp.text
    assert item_doc(api_client, crop_id)['review_dismissed_at']
    # the dismissal is a human claim in the item's history
    assert history(api_client, crop_id)[-1]['writer'] == 'human:review_dismiss'


def test_exclude_then_unexclude_round_trip(api_client: Any, label_cohort: list[str]) -> None:
    batch = label_cohort[10:13]
    placed = {c: placement(c) for c in batch}
    resp = api_client.post('/crops/batch_exclude', json={'crop_ids': batch, 'reason': 'blurry'})
    assert resp.status_code == 200, resp.text
    assert resp.json()['excluded'] == len(batch)
    for crop_id in batch:
        src = item_doc(api_client, crop_id)
        assert src['class_excluded'] is True
        assert src['excluded_reason'] == 'blurry'
        # Exclusion hides the item from the cluster readers; it never moves it.
        assert placement(crop_id) == placed[crop_id]
        assert src['class_validated'] is False

    resp = api_client.post('/crops/batch_unexclude', json={'crop_ids': batch})
    assert resp.status_code == 200, resp.text
    assert resp.json()['unexcluded'] == len(batch)
    for crop_id in batch:
        src = item_doc(api_client, crop_id)
        assert src['class_excluded'] is False
        assert src['excluded_reason'] is None
        assert placement(crop_id) == placed[crop_id]


def test_move_into_an_unknown_cluster_is_refused_and_writes_nothing(
    api_client: Any, label_cohort: list[str]
) -> None:
    batch = label_cohort[14:17]
    before = {c: (item_doc(api_client, c), history(api_client, c), placement(c)) for c in batch}
    unknown = '01a1b00f-8d37-77d2-a545-50e87fe15f60'
    resp = api_client.post('/crops/move', json={'crop_ids': batch, 'cluster_uid': unknown})
    assert resp.status_code == 400, resp.text
    assert unknown in resp.text
    after = {c: (item_doc(api_client, c), history(api_client, c), placement(c)) for c in batch}
    assert after == before


def test_flag_new_class_queues_for_the_curator(api_client: Any, label_cohort: list[str]) -> None:
    batch = label_cohort[18:20]
    resp = api_client.post(
        '/crops/flag_new_class', json={'crop_ids': batch, 'note': 'live-harness probe'}
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()['flagged'] == len(batch)
    for crop_id in batch:
        assert item_doc(api_client, crop_id)['needs_new_class'] is True
        # the claim carries the note; the item wire does not serve it
        assert newest_claim_payload(crop_id, 'needs_new_class')['note'] == 'live-harness probe'


def test_parallel_labels_of_one_item_do_not_tear_the_history(
    api_client: Any, label_cohort: list[str], class_ids: dict[str, int]
) -> None:
    """Two concurrent human labels on the same doc.

    OCC must serialize them: one wins outright, the other either retries
    onto the winner's version or surfaces the final-conflict error. Either
    way the stored history must be internally consistent — no duplicated
    or half-written entry.
    """
    tube, crate = class_ids[CLASS_NAMES[2]], class_ids[CLASS_NAMES[3]]
    crop_id = label_cohort[21]
    n_history_before = len(history(api_client, crop_id))

    def label(class_id: int) -> int:
        return api_client.put(f'/crops/{crop_id}/label', json={'class_id': class_id}).status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(label, (tube, crate)))

    assert 200 in statuses, statuses
    # A losing writer is allowed to 409/500 out, but never to corrupt state.
    assert all(s in (200, 409, 500) for s in statuses), statuses

    after = item_doc(api_client, crop_id)
    assert after['class_id'] in (tube, crate)
    entries = history(api_client, crop_id)
    n_wins = sum(1 for s in statuses if s == 200)
    assert len(entries) == n_history_before + n_wins, entries
    for entry in entries:
        # Every entry is a complete claim, not a partial write.
        assert set(entry) >= {'class_id', 'label_source', 'writer', 'at'}
        assert isinstance(entry['class_id'], int)
