"""The claims each label route's recorded write hands to ``apply``: one draft per item, carrying
the operation's id, built from the stored recipe of the operation."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from curation.seen_fakes import seen
from src.domain.claim_kinds import ClaimKind
from src.services.curation.label_ops.record import builder_for
from src.services.record.human import HUMAN_LABEL_WRITER
from tests._fake_args import fake_as


OP = '33333333-3333-4333-8333-333333333333'


async def _build_async(spec: dict[str, Any]) -> Any:
    return await builder_for(spec)(fake_as(AsyncSession, None), OP)


def _build(spec: dict[str, Any]) -> Any:
    return asyncio.run(_build_async(spec))


def _label_spec(**over: Any) -> dict[str, Any]:
    return {
        'kind': 'label',
        'class_id': 4,
        'class_name': 'car',
        'label_source': 'human',
        'writer': HUMAN_LABEL_WRITER,
        **over,
    }


def test_the_single_label_is_one_class_claim_of_the_operation() -> None:
    act = _build(_label_spec())(seen())
    [draft] = act.claims
    assert (draft.kind, draft.op_id, draft.payload.class_name) == (ClaimKind.CLASS_SET, OP, 'car')
    assert (draft.payload.via, draft.payload.label_source) == ('single', 'human')
    assert act.classified == {'class_id': 4, 'class_name': 'car', 'class_source': 'human'}


def test_the_batch_label_says_so_and_keeps_the_chosen_label_source() -> None:
    spec = _label_spec(writer='human:batch_label', label_source='human_confirmed')
    [draft] = _build(spec)(seen()).claims
    assert (draft.payload.via, draft.payload.label_source) == ('batch', 'human_confirmed')


def test_a_move_is_a_placement_claim_and_changes_no_class_event() -> None:
    act = _build({'kind': 'move', 'partition_id': 'p1', 'target_uid': 'u1'})(seen())
    [draft] = act.claims
    assert draft.kind is ClaimKind.CLASS_MOVED
    assert (draft.payload.partition_id, draft.payload.cluster_uid) == ('p1', 'u1')
    assert draft.op_id == OP
    assert act.classified is None


@pytest.mark.parametrize('kind', ['label', 'move'])
def test_the_draft_names_the_item_it_was_built_for(kind: str) -> None:
    spec = (
        _label_spec()
        if kind == 'label'
        else {'kind': 'move', 'partition_id': 'p', 'target_uid': 'u'}
    )
    item = seen(key=5)
    [draft] = _build(spec)(item).claims
    assert draft.subject.crop_id == item.view.crop_id
