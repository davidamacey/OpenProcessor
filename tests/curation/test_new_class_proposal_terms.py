"""DQ-M11: new-class proposals are one selection, and junk terms are flagged.

- ``GET /review/new_class_proposals/summary`` counts the items of the new-class selection (it used to count only
  ``vlm_new_class_pending`` rows, ignoring human / VLM ``needs_new_class``
  flags and dismissed / excluded items, so 164 != 191 live).
- A resolve for a term matches exactly the summary's count for that term.
- Terms that name a generic parent of registry classes, a non-object
  (blur, empty scene, ...), or an existing registry class are flagged by a
  served, configurable rule instead of being offered as a new class.
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import AsyncMock

import pytest
from _class_registry_fake import InMemoryRegistry
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.proposal_docs import in_proposal_queue, proposal_ids_stand_in
from src.services.curation.new_class_terms import ProposalTermRules, classify_term


@pytest.fixture
def registry(tmp_path: Any) -> InMemoryRegistry:
    reg = InMemoryRegistry()
    reg.add('sedan', group='cars')
    reg.add('class_b', group='group_b')
    return reg


def _client(
    docs: dict[str, dict[str, Any]], registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    from src.core.db_session import get_db
    from src.routers.curation import review_resolve, router as curation_router

    monkeypatch.setattr('src.routers.curation.get_class_registry', lambda: registry)
    monkeypatch.setattr(
        'src.services.curation.strategy_registry.resolve_effective_default',
        AsyncMock(return_value=None),
    )
    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = lambda: None  # no job is queued below 500 ids
    monkeypatch.setattr(review_resolve, '_pending_crop_ids', proposal_ids_stand_in(docs))
    _serve_summary_from(docs, registry, monkeypatch)
    return TestClient(app)


def _serve_summary_from(
    docs: dict[str, dict[str, Any]], registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The summary's record reads (their statements: ``tests/db/test_raw_labels.py``) answered from the
    documents: the queue members, their proposed names and the queue's summary total."""
    from contextlib import asynccontextmanager

    from src.db.repos import photo_reads
    from src.db.repos.raw_labels import ProposedName
    from src.routers.curation import review_proposals
    from src.services.curation import new_class_terms

    queue = [d for d in docs.values() if in_proposal_queue(d)]

    async def groups(_s: Any, _p: Any, _where: Any, *, size: int, samples: int) -> list[Any]:
        by_label: dict[str, list[str]] = {}
        for doc in queue:
            if doc.get('vlm_proposed_class'):
                by_label.setdefault(doc['vlm_proposed_class'], []).append(doc['crop_id'])
        ranked = sorted(by_label.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:size]
        return [ProposedName(label, len(ids), ids[:samples]) for label, ids in ranked]

    async def named(_s: Any, _p: Any, _where: Any) -> int:
        return sum(1 for doc in queue if doc.get('vlm_proposed_class'))

    async def totals(*_a: Any, **_k: Any) -> dict[str, int]:
        return {'new_class_proposals': len(queue)}

    async def scope(*_a: Any, **_k: Any) -> Any:
        from src.db.queries.item_filter import FilterScope

        return FilterScope()

    @asynccontextmanager
    async def tx(*_a: Any, **_k: Any) -> Any:
        yield

    async def pictures(_s: Any, _p: Any, crop_ids: Any) -> dict[str, Any]:
        return {c: photo_reads.CropPicture('aaaaaaaaaaaa', 9) for c in crop_ids}

    monkeypatch.setattr(new_class_terms.photo_reads, 'crop_pictures', pictures)
    monkeypatch.setattr(new_class_terms, 'project_api_base', lambda: '/p')
    monkeypatch.setattr(new_class_terms.raw_labels, 'proposal_groups', groups)
    monkeypatch.setattr(new_class_terms.raw_labels, 'proposal_named_count', named)
    monkeypatch.setattr(new_class_terms, 'tab_totals', totals)
    monkeypatch.setattr(new_class_terms, 'resolve_scope', scope)
    monkeypatch.setattr(new_class_terms, 'project_tx', tx)
    monkeypatch.setattr(new_class_terms, 'current_registry', lambda: _snapshot(registry))
    monkeypatch.setattr(review_proposals, 'current_project_id', lambda: uuid.UUID(int=77))


async def _snapshot(registry: InMemoryRegistry) -> Any:
    return await registry.snapshot()


def _pending(crop_id: str, label: str, **extra: Any) -> dict[str, Any]:
    return {
        'crop_id': crop_id,
        'class_source': 'vlm_new_class_pending',
        'vlm_proposed_class': label,
        'needs_new_class': True,
        **extra,
    }


def _docs() -> dict[str, dict[str, Any]]:
    return {
        'p1': _pending('p1', 'sidecar'),
        'p2': _pending('p2', 'sidecar'),
        # A VLM-labelled row that also asked for a new class.
        'u1': {
            'crop_id': 'u1',
            'class_source': 'vlm_unmatched',
            'vlm_proposed_class': 'sidecar',
            'needs_new_class': True,
        },
        # Human flag without a proposed name.
        'h1': {'crop_id': 'h1', 'class_source': 'vlm', 'needs_new_class': True},
        # Out of every review queue: must be out of the summary too.
        'dismissed': _pending('dismissed', 'sidecar', review_dismissed_at='2026-09-24T00:00:00Z'),
        'excluded': _pending('excluded', 'sidecar', class_excluded=True),
        'm1': _pending('m1', 'motorcycle'),
        'b1': _pending('b1', 'abstract_blur'),
        'e1': _pending('e1', 'empty_road'),
        'c1': _pending('c1', 'Cars'),
        's1': _pending('s1', 'sedan'),
        # R5: the VLM gave no answer at all -- must not surface as "needs
        # a new class" for a term that was never proposed.
        'no_answer1': {
            'crop_id': 'no_answer1',
            'class_source': None,
            'vlm_class_empty_reason': 'no_answer',
            'needs_new_class': True,
        },
        # R5: a stale flag on an item that already has a resolved
        # class_id (e.g. left over from before a later reclassify/human
        # label settled it, or a human flag fired on an already-classed
        # item) -- it no longer needs a new class.
        'already_classed': _pending('already_classed', 'adventurebike', class_id=1),
    }


def test_summary_counts_the_queue_selection(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The queue's own members (and that no_answer and already-classed items stay out of it) are
    proved on PostgreSQL by ``tests/db/test_review_new_class_queue.py``; the summary reads
    the record's summary total and counts the same nine."""
    client = _client(_docs(), registry, monkeypatch)
    summary = client.get('/curation/projects/default/review/new_class_proposals/summary').json()
    assert summary['total_pending'] == 9
    assert summary['without_term'] == 1
    counted = sum(t['count'] for t in summary['top_terms'] + summary['flagged_terms'])
    assert counted + summary['without_term'] == summary['total_pending']


def test_every_sample_serves_its_thumbnail_with_the_content_cache_key(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(_docs(), registry, monkeypatch)
    summary = client.get('/curation/projects/default/review/new_class_proposals/summary').json()
    for term in summary['top_terms'] + summary['flagged_terms']:
        assert term['sample_thumbnail_urls'] == [
            f'/p/crops/{c}/thumbnail?v=9&c=aaaaaaaaaaaa' for c in term['sample_crop_ids']
        ]
        assert term['sample_crop_ids']


def test_term_count_equals_resolve_match(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(_docs(), registry, monkeypatch)
    summary = client.get('/curation/projects/default/review/new_class_proposals/summary').json()
    sidecar = {t['label']: t for t in summary['top_terms']}['sidecar']
    assert sidecar['count'] == 3
    r = client.post(
        '/curation/projects/default/review/new_class_proposals/resolve',
        params={'dry_run': True},
        json={'label': 'sidecar', 'create': {'class_name': 'sidecar', 'group': 'bikes'}},
    )
    assert r.status_code == 200, r.text
    assert r.json()['matched'] == sidecar['count']
    assert sorted(r.json()['matched_ids']) == ['p1', 'p2', 'u1']


def test_resolve_selects_the_vlm_flagged_row_too(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.routers.curation import review_resolve
    from src.services.curation.new_class_resolve import ResolveOutcome

    handed: list[list[str]] = []

    async def resolve(crop_ids: Any, params: dict[str, Any]) -> ResolveOutcome:
        handed.append(list(crop_ids))
        return ResolveOutcome(list(crop_ids), [])

    monkeypatch.setattr(review_resolve, 'resolve_items', resolve)
    client = _client(_docs(), registry, monkeypatch)
    class_id = registry.load().classes[0].class_id
    r = client.post(
        '/curation/projects/default/review/new_class_proposals/resolve',
        json={'label': 'sidecar', 'class_id': class_id},
    )
    assert r.status_code == 200, r.text
    assert sorted(r.json()['updated_ids']) == ['p1', 'p2', 'u1']
    # Out-of-queue items (dismissed, excluded) are never swept up by a resolve.
    assert [sorted(ids) for ids in handed] == [['p1', 'p2', 'u1']]


def test_configured_and_registry_rules_flag_terms(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_NEW_CLASS_GENERIC_TERMS', 'motorcycle, vehicle')
    monkeypatch.setenv('OP_NEW_CLASS_NON_OBJECT_TERMS', 'blur,empty_road')
    client = _client(_docs(), registry, monkeypatch)
    body = client.get('/curation/projects/default/review/new_class_proposals/summary').json()

    assert [t['label'] for t in body['top_terms']] == ['sidecar']
    flagged = {t['label']: t for t in body['flagged_terms']}
    assert flagged['motorcycle']['flag'] == 'generic_parent'
    assert flagged['Cars']['flag'] == 'generic_parent'  # a registry group name
    assert flagged['abstract_blur']['flag'] == 'non_object'  # token match
    assert flagged['empty_road']['flag'] == 'non_object'  # whole-term match
    assert flagged['sedan']['flag'] == 'existing_class'
    assert flagged['sedan']['class_id'] == registry.load().classes[0].class_id
    assert all(t['flag'] is None for t in body['top_terms'])

    rules = body['term_rules']
    assert rules['generic_terms'] == ['motorcycle', 'vehicle']
    assert rules['non_object_terms'] == ['blur', 'empty_road']
    assert rules['registry_groups_are_generic'] is True
    assert rules['existing_classes_flagged'] is True


def test_no_configured_rule_flags_only_registry_matches(
    registry: InMemoryRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_NEW_CLASS_GENERIC_TERMS', raising=False)
    monkeypatch.delenv('OP_NEW_CLASS_NON_OBJECT_TERMS', raising=False)
    client = _client(_docs(), registry, monkeypatch)
    body = client.get('/curation/projects/default/review/new_class_proposals/summary').json()
    assert {t['label'] for t in body['flagged_terms']} == {'Cars', 'sedan'}
    assert body['term_rules']['generic_terms'] == []


def test_non_object_prefix_rule_flags_a_family_of_terms() -> None:
    """L3: a rule ending in '*' flags every term/token it prefixes, not
    just an exact literal ('unidentifiable_vehicle', not just
    'unidentifiable')."""
    rules = ProposalTermRules(
        generic_terms=frozenset(),
        non_object_terms=frozenset({'unidentifiable_*'}),
        registry_groups=frozenset(),
        existing_classes={},
    )
    assert classify_term('unidentifiable_vehicle', rules) == ('non_object', None)
    assert classify_term('unidentifiable', rules) == ('non_object', None)
    assert classify_term('sedan', rules) == (None, None)


def test_non_object_suffix_rule_flags_a_family_of_terms() -> None:
    """L3: a rule starting with '*' flags every term/token it suffixes
    ('dark_scene', 'night_scene', ... from one '*_scene' rule)."""
    rules = ProposalTermRules(
        generic_terms=frozenset(),
        non_object_terms=frozenset({'*_scene'}),
        registry_groups=frozenset(),
        existing_classes={},
    )
    assert classify_term('dark_scene', rules) == ('non_object', None)
    assert classify_term('night_scene', rules) == ('non_object', None)
    assert classify_term('scenery', rules) == (None, None)


def test_non_object_prefix_rule_matches_a_token_not_just_the_whole_term() -> None:
    """'blur*' flags 'blurred_object' via its 'blurred' token, not just a
    term that is literally 'blur' or starts with 'blur'."""
    rules = ProposalTermRules(
        generic_terms=frozenset(),
        non_object_terms=frozenset({'blur*'}),
        registry_groups=frozenset(),
        existing_classes={},
    )
    assert classify_term('blurred_object', rules) == ('non_object', None)
    assert classify_term('object_clear', rules) == (None, None)


def test_generic_terms_match_whole_terms_only() -> None:
    rules = ProposalTermRules(
        generic_terms=frozenset({'car'}),
        non_object_terms=frozenset(),
        registry_groups=frozenset(),
        existing_classes={},
    )
    assert classify_term('car', rules) == ('generic_parent', None)
    # A specific kind of car is a legitimate proposal, not its parent.
    assert classify_term('sports_car', rules) == (None, None)
