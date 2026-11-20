"""An item as a human act sees it (``human.Seen``), built from the real fold with chosen fields of
its state, so the act builders are tested on the rule they run, with no database."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.domain.claim_builders import ItemView
from src.domain.fold import fold_item
from src.domain.fold_state import BoxState, FoldSettings
from src.domain.results import (
    DEFAULT_PRECEDENCE,
    DetectionResult,
    ItemInputs,
    ItemRow,
    RegistryClass,
    RegistrySnapshot,
)
from src.services.record.human import Seen


if TYPE_CHECKING:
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
