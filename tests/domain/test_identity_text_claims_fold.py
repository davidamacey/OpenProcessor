"""Emptying the claims that hold a reading changes the text columns of the fold and nothing else.

The purge of text on an object keeps every claim id and removes only the text of ``box_text_set`` and
``box_created`` claims (``src.domain.claim_text``). A claim's id is its rank in every fold layer, in the
pin of the item's box, in the order of the operations that undo steps back over and in the revision
counters, so the proof is by property: fold varied seeded histories before and after, and compare the
whole item state (revisions, geometry, pin, region generation, verdict, label source, undo order) and
every box except its ``text*`` fields. ``test_a_rewrite_that_renumbers_the_claims_is_caught`` runs the
rejected design (the box's claims re-inserted with new, higher ids) through the same comparison and
requires it to differ, so the property is shown able to fail. Seeds are fixed: a failure names its seed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import random
from typing import TYPE_CHECKING, Any

import pytest

from src.domain.claim_builders import LiveOperation, withdraw_operation
from src.domain.claim_kinds import ClaimKind
from src.domain.claim_payloads import PAYLOAD_MODELS
from src.domain.claim_text import holds_reading, without_reading
from src.domain.fold import fold_item
from src.domain.region_boxes import RegionBox
from src.domain.region_edit_rules import BoxEdit
from src.services.curation.label_undo import live_operations
from tests.domain.fold_support import REGISTRY, SETTINGS, RefusedError
from tests.domain.fold_world import FoldWorld
from tests.domain.world_acts import random_sequence


if TYPE_CHECKING:
    from src.domain.claims import Claim
    from src.domain.results import ItemInputs

SEEDS = range(300)
MACHINE_BOXES = ((0.12, 0.12, 0.28, 0.28), (0.3, 0.3, 0.46, 0.46))
DRAWN_BOXES = ((0.15, 0.15, 0.3, 0.3), (0.32, 0.32, 0.48, 0.48), (0.2, 0.35, 0.45, 0.48))


def history(seed: int) -> FoldWorld:
    """A seeded history: a person's acts (labels, boxes drawn, typed, moved, deleted, verdicts), a
    machine's (re-detections, region writes that add a generation) and the undo of a label."""
    classifier, acts = random_sequence(seed, length=14)
    world = FoldWorld(classifier)
    rng = random.Random(seed)
    for act in acts:
        if act[0] == 'region_write':
            box = RegionBox(
                box_id=f'b9{rng.randrange(9)}',
                bbox_norm=rng.choice(MACHINE_BOXES),
                state='proposed',
            )
            world.region_write_with([box], bump_seq=False)
            continue
        with contextlib.suppress(RefusedError):
            world.apply(act)
        if rng.random() < 0.3:
            drawn = BoxEdit(bbox=rng.choice(DRAWN_BOXES), text=f'AB{rng.randrange(99)}')
            with contextlib.suppress(RefusedError):
                world._put([*world._keep(), drawn])
        if rng.random() < 0.2:
            with contextlib.suppress(RefusedError):
                world.apply(('box_text', rng.randrange(3), f'ZX{rng.randrange(99)}'))
        if rng.random() < 0.15:
            undo_newest_region_edit(world)
    return world


def undo_newest_region_edit(world: FoldWorld) -> None:
    """The step-back of a person's newest live region edit: its claims are withdrawn."""
    edits = [
        (op, held)
        for op, held in live_operations(world.log.claims).items()
        if world.ops.get(op) == 'region_edit'
    ]
    if edits:
        op, held = edits[-1]
        chosen = LiveOperation(op, 'region_edit', tuple(c.claim_id for c in held))
        world.log.add(withdraw_operation(world.view(), chosen, op_id=world._op('region_undo')))


def holding(claims: list[Claim]) -> list[Claim]:
    return [c for c in claims if holds_reading(c.kind, _stored(c))]


def _stored(claim: Claim) -> dict[str, Any]:
    return claim.payload.model_dump(mode='json')


def emptied(claim: Claim) -> Claim:
    """The claim as the purge leaves it: same id, same everything, no text."""
    if not holds_reading(claim.kind, _stored(claim)):
        return claim
    model = PAYLOAD_MODELS[claim.kind]
    payload = model.model_validate(without_reading(_stored(claim)))
    return dataclasses.replace(claim, payload=payload)


def renumbered(claims: list[Claim]) -> list[Claim]:
    """The rejected design: the typed readings are deleted with their withdraws, and every other
    claim of a box that holds a reading is inserted again after all the others, in its order, under
    a new id (a withdraw names its target's new id)."""
    boxes = {(c.subject.crop_id, c.subject.box_id) for c in holding(claims)}
    typed = {c.claim_id for c in holding(claims) if c.kind is ClaimKind.BOX_TEXT_SET}
    kept = [c for c in claims if c.claim_id not in typed and c.withdraws_claim_id not in typed]
    moved = [c for c in kept if (c.subject.crop_id, c.subject.box_id) in boxes]
    top = max((c.claim_id for c in claims), default=0)
    fresh = {c.claim_id: top + 1 + i for i, c in enumerate(moved)}
    out = [c for c in kept if c.claim_id not in fresh]
    for c in moved:
        target = fresh.get(c.withdraws_claim_id) if c.withdraws_claim_id is not None else None
        out.append(
            dataclasses.replace(emptied(c), claim_id=fresh[c.claim_id], withdraws_claim_id=target)
        )
    return sorted(out, key=lambda c: c.claim_id)


def fold(world: FoldWorld, claims: list[Claim]) -> Any:
    inputs: ItemInputs = dataclasses.replace(world.inputs(), claims=tuple(claims))
    return fold_item(inputs, REGISTRY, SETTINGS)


def without_text_columns(fold_result: Any) -> tuple[Any, list[dict[str, Any]]]:
    boxes = [
        {k: v for k, v in dataclasses.asdict(b).items() if not k.startswith('text')}
        for b in fold_result.boxes
    ]
    return dataclasses.asdict(fold_result.state), boxes


def operations(claims: list[Claim]) -> list[tuple[str, list[int]]]:
    return [(op, [c.claim_id for c in held]) for op, held in live_operations(claims).items()]


@pytest.mark.parametrize('seed', SEEDS)
def test_emptying_the_readings_changes_only_the_text_columns(seed: int) -> None:
    world = history(seed)
    claims = list(world.log.claims)
    before, after = fold(world, claims), fold(world, [emptied(c) for c in claims])
    if before is None:
        assert after is None
        return
    assert after is not None
    assert without_text_columns(after) == without_text_columns(before), seed
    assert operations([emptied(c) for c in claims]) == operations(claims), seed


def test_the_histories_exercise_readings_in_many_shapes() -> None:
    typed = drawn = both = withdrawn = 0
    for seed in SEEDS:
        claims = history(seed).log.claims
        kinds = {c.kind.value for c in holding(claims)}
        typed += 'box_text_set' in kinds
        drawn += 'box_created' in kinds
        both += kinds == {'box_text_set', 'box_created'}
        withdrawn += any(
            c.withdraws_claim_id in {h.claim_id for h in holding(claims)} for c in claims
        )
    assert min(typed, drawn) >= 30, (typed, drawn)
    assert withdrawn >= 5, withdrawn


def test_a_purged_reading_keeps_the_lock_of_the_box_a_person_typed() -> None:
    locked = 0
    for seed in SEEDS:
        world = history(seed)
        claims = list(world.log.claims)
        before, after = fold(world, claims), fold(world, [emptied(c) for c in claims])
        if before is None or after is None:
            continue
        for b, a in zip(before.boxes, after.boxes, strict=True):
            assert a.locked == b.locked, seed
            locked += b.locked and b.text_source == 'human'
    assert locked > 20


def test_a_rewrite_that_renumbers_the_claims_is_caught() -> None:
    differing = 0
    for seed in SEEDS:
        world = history(seed)
        claims = list(world.log.claims)
        if not holding(claims):
            continue
        before, after = fold(world, claims), fold(world, renumbered(claims))
        if before is None or after is None:
            continue
        differing += without_text_columns(after) != without_text_columns(before) or operations(
            renumbered(claims)
        ) != operations(claims)
    assert differing >= 10, 'the comparison cannot tell the rejected design from the right one'
