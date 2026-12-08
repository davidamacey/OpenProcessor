"""Assist run scopes: what a target resolves to, what is skipped, and how the
sample is drawn. Method independent: only the stored ``cluster_uid`` is read."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.region_fp_rows import ItemBoxRow
from src.domain.assist_sampling import MAX_ASSIST_ITEMS
from src.services.curation.assist import member_reads, scope as scope_mod
from src.services.curation.assist.member_reads import Members
from src.services.curation.assist.models import AssistRunRequest, validate_request
from src.services.curation.assist.scope import membership_digest, membership_overlap, resolve_scope


CLUSTER = '6f1c1d3e-0a7e-4c55-9d5e-2f0f8f2a9b11'
OTHER = '0c9a9f5e-3b7d-4a6f-8f0e-5d1b2c3d4e5f'


class _World:
    """The record's answers for the targets, over a few documents: what the reads in
    ``member_reads`` return (they are proven against PostgreSQL in tests/db/test_assist_member_reads.py)."""

    def __init__(self, count: int = 40, *, over: int | None = None) -> None:
        total = over if over is not None else count
        self.docs: dict[str, dict[str, Any]] = {
            f'm{i:04d}': {'cluster': CLUSTER} for i in range(total)
        }
        self.docs['hold'] = {'cluster': CLUSTER, 'holdout': True}
        self.docs['excl'] = {'cluster': CLUSTER, 'excluded': True}
        self.docs['human'] = {'cluster': CLUSTER, 'class_locked': True}
        self.docs['elsewhere'] = {'cluster': OTHER}

    def install(self, monkeypatch: pytest.MonkeyPatch) -> _World:
        async def filter_members(flt: Any) -> Members:
            ids = [
                i
                for i, d in sorted(self.docs.items())
                if str(flt.cluster_uids[0]) == d['cluster']
                and not d.get('holdout')
                and not d.get('excluded')
            ]
            held = sum(
                1
                for d in self.docs.values()
                if str(flt.cluster_uids[0]) == d['cluster'] and d.get('holdout')
            )
            shelved = sum(
                1
                for d in self.docs.values()
                if str(flt.cluster_uids[0]) == d['cluster'] and d.get('excluded')
            )
            return Members(ids, held, shelved, {})

        async def crop_members(crop_ids: Any) -> Members:
            found = [c for c in crop_ids if c in self.docs]
            visible = [
                c
                for c in found
                if not self.docs[c].get('holdout') and not self.docs[c].get('excluded')
            ]
            return Members(
                visible,
                sum(1 for c in found if self.docs[c].get('holdout')),
                sum(
                    1
                    for c in found
                    if self.docs[c].get('excluded') and not self.docs[c].get('holdout')
                ),
                {c: n for n, c in enumerate(visible)},
                not_found=len(crop_ids) - len(found),
            )

        async def split(ids: Any) -> tuple[list[str], list[str]]:
            return (
                [i for i in ids if not self.docs[i].get('class_locked')],
                [i for i in ids if self.docs[i].get('class_locked')],
            )

        monkeypatch.setattr(member_reads, 'filter_members', filter_members)
        monkeypatch.setattr(member_reads, 'crop_members', crop_members)
        monkeypatch.setattr(scope_mod, 'split_by_class_lock', split)
        return self


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    return _World().install(monkeypatch)


def _request(target: dict[str, Any], **over: Any) -> AssistRunRequest:
    return AssistRunRequest.model_validate({'target': target, 'actions': ['classify'], **over})


def _cluster() -> dict[str, Any]:
    return {'kind': 'cluster', 'cluster_uid': CLUSTER}


async def _code(coro: Any) -> tuple[int, str]:
    with pytest.raises(RequestRejectedError) as info:
        await coro
    return info.value.status_code, info.value.detail['error']


def test_segment_without_its_spec_is_refused() -> None:
    request = AssistRunRequest.model_validate({'target': _cluster(), 'actions': ['segment']})
    with pytest.raises(RequestRejectedError) as info:
        validate_request(request)
    assert info.value.detail['error'] == 'invalid_request'


@pytest.mark.asyncio
async def test_a_cluster_resolves_visible_members_and_counts_the_skipped(world: _World) -> None:
    scope = await resolve_scope(_request(_cluster()))
    assert len(scope.members) == 41  # 40 + the person-labelled one
    assert 'hold' not in scope.members
    assert 'excl' not in scope.members
    assert 'elsewhere' not in scope.members
    assert (scope.skipped.holdout, scope.skipped.excluded) == (1, 1)
    assert scope.skipped.class_locked == 1
    assert scope.class_locked_ids == {'human'}
    assert set(scope.sampled_ids) == set(scope.members)


@pytest.mark.asyncio
async def test_an_unknown_cluster_is_a_404(world: _World) -> None:
    assert await _code(
        resolve_scope(
            _request({**_cluster(), 'cluster_uid': '9d2b7e44-1c3a-4e8b-a7d6-0b5f4c3e2a10'}),
        )
    ) == (404, 'not_found')


@pytest.mark.asyncio
async def test_a_filter_the_record_refuses_is_an_invalid_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def refuse(_flt: Any) -> Members:
        raise ValueError('Filtering by x is not available yet')

    monkeypatch.setattr(member_reads, 'filter_members', refuse)

    assert await _code(resolve_scope(_request(_cluster()))) == (422, 'invalid_request')


def test_the_digest_is_stable_under_reordering_and_sensitive_to_membership() -> None:
    ids = ['c', 'a', 'b']
    assert membership_digest(ids) == membership_digest(['a', 'b', 'c'])
    assert membership_digest(ids) != membership_digest(['a', 'b'])
    assert membership_digest(ids).startswith('sha256:')


def test_overlap_reports_how_much_membership_survived() -> None:
    same = membership_overlap(['a', 'b'], ['b', 'a'])
    assert (same['changed'], same['jaccard']) == (False, 1.0)
    moved = membership_overlap(['a', 'b', 'c', 'd'], ['c', 'd', 'e', 'f'])
    assert (moved['changed'], moved['overlap'], moved['count']) == (True, 2, 4)
    assert moved['jaccard'] == pytest.approx(2 / 6)


@pytest.mark.asyncio
async def test_a_representative_sample_is_reproducible(world: _World) -> None:
    request = _request(_cluster(), sample={'mode': 'representative', 'seed': 4})
    scope = await resolve_scope(request)
    assert len(scope.sampled_ids) == 13  # ceil(2 * sqrt(41)) = 13
    again = await resolve_scope(request)
    assert again.sampled_ids == scope.sampled_ids
    other = await resolve_scope(_request(_cluster(), sample={'mode': 'representative', 'seed': 5}))
    assert other.sampled_ids != scope.sampled_ids


@pytest.mark.asyncio
async def test_a_crops_target_keeps_the_callers_order_and_skips_holdout_and_missing(
    world: _World,
) -> None:
    target = {'kind': 'crops', 'crop_ids': ['m0003', 'hold', 'm0001', 'nope', 'excl']}
    scope = await resolve_scope(_request(target))
    assert scope.sampled_ids == ['m0003', 'm0001']
    assert (scope.skipped.holdout, scope.skipped.excluded, scope.skipped.not_found) == (1, 1, 1)


@pytest.mark.asyncio
async def test_a_filter_target_selects_by_the_item_filter(world: _World) -> None:
    target = {'kind': 'filter', 'filter': {'cluster_uids': [OTHER]}}
    scope = await resolve_scope(_request(target))
    assert scope.members == ['elsewhere']


@pytest.mark.asyncio
async def test_a_boxes_target_keeps_the_named_boxes_the_item_has_and_counts_the_rest(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boxes(keys: Any) -> dict[int, list[ItemBoxRow]]:
        assert list(keys) == [0, 1]  # the visible members' keys, once
        machine = ItemBoxRow(0, 1, 'b1', 'proposed', (0.1, 0.1, 0.5, 0.5), 3, False, None)
        owned = ItemBoxRow(0, 2, 'b2', 'accepted', (0.2, 0.2, 0.6, 0.6), None, False, None)
        return {0: [machine, owned], 1: [replace(machine, item_key=1, box_key=3)]}

    monkeypatch.setattr(scope_mod, 'read_item_boxes', boxes)
    target = {
        'kind': 'boxes',
        'boxes': [
            {'crop_id': 'm0000', 'box_id': 'b1'},
            {'crop_id': 'm0000', 'box_id': 'b2'},
            {'crop_id': 'm0000', 'box_id': 'gone'},
            {'crop_id': 'm0001', 'box_id': 'b1'},
            {'crop_id': 'hold', 'box_id': 'b1'},
            {'crop_id': 'nope', 'box_id': 'b1'},
        ],
    }

    scope = await resolve_scope(_request(target, actions=['verify']))

    assert scope.members == ['m0000', 'm0001']
    assert scope.box_ids == {'m0000': ['b1', 'b2'], 'm0001': ['b1']}
    assert (scope.skipped.box_not_found, scope.skipped.box_locked) == (1, 1)
    assert (scope.skipped.holdout, scope.skipped.not_found) == (1, 1)


def test_a_crops_target_with_a_representative_sample_is_refused() -> None:
    request = _request({'kind': 'crops', 'crop_ids': ['a01']}, sample={'mode': 'representative'})
    with pytest.raises(RequestRejectedError) as info:
        validate_request(request)
    assert (info.value.status_code, info.value.detail['error']) == (422, 'invalid_request')


def test_an_empty_filter_is_refused() -> None:
    with pytest.raises(RequestRejectedError) as info:
        validate_request(_request({'kind': 'filter', 'filter': {}}))
    assert info.value.detail['error'] == 'invalid_request'


def test_an_empty_filter_is_refused_in_words_a_person_can_act_on() -> None:
    """The assist dialog shows this sentence when it opens with nothing in scope."""
    with pytest.raises(RequestRejectedError) as info:
        validate_request(_request({'kind': 'filter', 'filter': {}}))
    message = info.value.detail['message']
    assert message.startswith('Choose what to label first')
    assert 'Auto-label' in message
    assert 'filter target' not in message


def test_a_size_without_a_representative_sample_is_refused() -> None:
    with pytest.raises(RequestRejectedError):
        validate_request(_request(_cluster(), sample={'mode': 'all', 'size': 5}))


@pytest.mark.parametrize('bad', [{'actions': []}, {'actions': ['bogus']}, {'bogus': 1}])
def test_unknown_or_empty_actions_and_keys_fail_the_schema(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match='validation error'):
        AssistRunRequest.model_validate({'target': _cluster(), 'actions': ['classify'], **bad})


@pytest.mark.asyncio
async def test_mode_all_over_the_cap_is_assist_too_large(monkeypatch: pytest.MonkeyPatch) -> None:
    _World(over=MAX_ASSIST_ITEMS + 1).install(monkeypatch)
    assert await _code(resolve_scope(_request(_cluster()))) == (422, 'assist_too_large')
    ok = await resolve_scope(_request(_cluster(), sample={'mode': 'representative'}))
    assert len(ok.sampled_ids) == 64
