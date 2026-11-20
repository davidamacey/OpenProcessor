"""An item as a human act sees it (``human.Seen``), built from the real fold with chosen fields of
its state, so the act builders are tested on the rule they run, with no database."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.domain.claim_builders import ItemView
from src.domain.claims import commit
from src.domain.fold import fold_item
from src.domain.fold_state import BoxState, FoldSettings, ItemFold
from src.domain.results import (
    DEFAULT_PRECEDENCE,
    DetectionResult,
    ItemInputs,
    ItemRow,
    MachineBox,
    RegionResult,
    RegistryClass,
    RegistrySnapshot,
)
from src.services.record.human import Builder, Seen


if TYPE_CHECKING:
    from src.domain.claim_payloads import Box4
    from src.domain.claims import Claim


T0 = datetime(2026, 1, 1, tzinfo=UTC)
BOX = (0.1, 0.1, 0.9, 0.9)
SETTINGS = FoldSettings('primary', DEFAULT_PRECEDENCE)
REGISTRY = RegistrySnapshot((RegistryClass(4, 'car'), RegistryClass(7, 'person')))


def seen(
    *,
    detection: DetectionResult | None = None,
    key: int = 1,
    boxes: Sequence[BoxState] = (),
    claims: Sequence[Claim] = (),
    **state: Any,
) -> Seen:
    """One item with a detector box; ``state`` overrides fields of its folded ``ItemState``, ``boxes``
    its folded region boxes and ``claims`` the log the act reads (``commit`` of a builder's drafts)."""
    detections = (
        detection
        or DetectionResult(
            'detector', 'primary', '1', BOX, T0, class_name='car', confidence=0.97, analyser_id=1
        ),
    )
    inputs = ItemInputs(
        item=ItemRow(crop_id=f'{key:032x}', photo_key=7, created_at=T0),
        frame=1,
        detections=detections,
        claims=tuple(claims),
    )
    fold = fold_item(inputs, REGISTRY, SETTINGS)
    assert fold is not None
    fold = replace(fold, state=replace(fold.state, **state), boxes=tuple(boxes))
    view = ItemView(
        crop_id=inputs.item.crop_id,
        photo_key=7,
        frame=1,
        bbox=fold.state.bbox,
        machine_bbox=BOX,
    )
    return Seen(key, view, inputs, fold)


def machine_inputs(
    boxes: Sequence[MachineBox], *, status: str = 'detected', bbox: Box4 = BOX
) -> ItemInputs:
    """An item whose region stage left ``boxes`` and ``status``, for a person's act on the real fold."""
    return ItemInputs(
        item=ItemRow(
            crop_id=f'{1:032x}', photo_key=7, created_at=T0, box_seq=len(boxes), region_seq=1
        ),
        frame=1,
        detections=(
            DetectionResult(
                'detector',
                'primary',
                '1',
                bbox,
                T0,
                class_name='car',
                confidence=0.97,
                analyser_id=1,
            ),
        ),
        region=RegionResult(status, verifier='vlm', set_complete=True),
        boxes=tuple(boxes),
    )


def seen_of(inputs: ItemInputs) -> Seen:
    """The act's view of ``inputs`` as the fold folds them."""
    fold = fold_item(inputs, REGISTRY, SETTINGS)
    assert fold is not None
    view = ItemView(
        crop_id=inputs.item.crop_id,
        photo_key=7,
        frame=1,
        bbox=fold.state.bbox,
        machine_bbox=inputs.detections[0].bbox,
    )
    return Seen(1, view, inputs, fold)


def refolded_after(inputs: ItemInputs, builder: Builder) -> ItemFold:
    """The item folded again once the person's act ``builder`` made on ``inputs`` is in the log."""
    act = builder(seen_of(inputs))
    claims = tuple(commit(d, claim_id=i + 1, at=T0) for i, d in enumerate(act.claims))
    fold = fold_item(replace(inputs, claims=claims), REGISTRY, SETTINGS)
    assert fold is not None
    return fold
