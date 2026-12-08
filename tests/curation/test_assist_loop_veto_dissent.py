"""Ground truth the node already holds overrules the VLM's agreement, and a sampled member that
disagreed keeps its own answer instead of the node's class.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from curation.assist_loop_fakes import ITEMS, FakeVlm, World, decisions, drive, make_world
from src.domain.loop_stats import required_sample
from src.domain.loop_tree import child_sample


if TYPE_CHECKING:
    from curation.assist_loop_fakes import LoopEnv

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('readable_crops')]

ROOT = 10001


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = make_world(monkeypatch)
    w.add_cluster(ROOT, {'car': 200}, prefix='a')
    return w


def _human(world: World, crop_id: str, name: str) -> None:
    world.add_item(
        crop_id,
        ROOT,
        name,
        class_id=world.class_id(name),
        class_name=name,
        class_source='human',
        label_source='human',
        class_validated=True,
    )


def test_validated_members_disagreeing_block_the_pass(world: World, loop_env: LoopEnv) -> None:
    for i in range(3):
        _human(world, f'h{i}', 'truck')  # the VLM confuses trucks for cars in this root

    run = asyncio.run(drive(world, loop_env, FakeVlm(world.truth), max_depth=0))

    assert decisions(run.record) == {'r10001': 'review_leaf'}
    decision = run.record.tree.node('r10001').decision
    assert decision['vetoed'] is True
    assert decision['class_name'] == 'car'
    assert not any(
        d['class_source'] == 'assist_propagated' for d in world.items.docs(ITEMS).values()
    )


def test_fewer_than_three_validated_members_do_not_veto(world: World, loop_env: LoopEnv) -> None:
    for i in range(2):
        _human(world, f'h{i}', 'truck')

    run = asyncio.run(drive(world, loop_env, FakeVlm(world.truth), max_depth=0))

    assert decisions(run.record) == {'r10001': 'pass'}


def test_validated_members_agreeing_do_not_veto(world: World, loop_env: LoopEnv) -> None:
    for i in range(5):
        _human(world, f'h{i}', 'car')

    run = asyncio.run(drive(world, loop_env, FakeVlm(world.truth), max_depth=0))

    assert decisions(run.record) == {'r10001': 'pass'}


def test_a_dissenting_sampled_member_keeps_its_own_vlm_answer(
    world: World, loop_env: LoopEnv
) -> None:
    eligible = sorted(world.truth)
    first_draw = child_sample(
        [], eligible, required_sample(200, 0.9, 0.025, 0), seed=0, path='r10001'
    )
    dissenter, agreer = first_draw.draw[:2]
    vlm = FakeVlm(world.truth, answers={dissenter: 'van'})

    run = asyncio.run(drive(world, loop_env, vlm, max_depth=0))

    assert decisions(run.record) == {'r10001': 'pass'}
    doc = world.doc(dissenter)
    assert (doc['class_name'], doc['class_source']) == ('van', 'vlm')
    agreeing = world.doc(agreer)
    assert (agreeing['class_name'], agreeing['class_source']) == ('car', 'vlm')
    node = run.record.tree.node('r10001')
    assert dissenter not in asyncio.run(run.record.written_ids(node))
    assert node.propagated['skipped']['dissent'] == 1
