"""A source item through the page writer's own carry steps, then through the fold (no database).

:func:`carry` runs ``_Writer._attach`` and ``_Writer._carry`` with the repository calls replaced by
recorders: the claims and opinion rows are what a combine would write. :func:`fold_in_target` reads
them as the target does: its claims are made at the combine, a copied row keeps the time of its
source, and a row the writer dates at the write is later than every claim of the combine.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from src.services.projects.combine import record_copy
from src.services.projects.combine.page_plan import PagePlan
from tests.domain.fold_support import (
    BOX,
    REGISTRY,
    SOURCE_ANALYSER,
    Log,
    folded,
    inputs,
    opinion,
    t,
)

from .source_fakes import item, mapping, photo


if TYPE_CHECKING:
    import pytest
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import Claim, ClaimDraft
    from src.domain.fold_state import ItemFold
    from src.domain.results import ClassOpinion, DetectionResult, RegistrySnapshot
    from src.services.projects.combine.source import SourcePage
    from src.services.record.apply import FoldContext


COMBINED_AT = 1000.0
"""The claim clock of the target: every claim of the combine is made after this."""
WRITTEN_AT = 2000.0
"""Where a row dated at its write stands: after the claims of the combine."""
CLASS_IDS = {'car': 1, 'truck': 2, 'bus': 3, 'van': 4}
TARGET_KEY = 5


def row(source: str, class_name: str, *, at: float) -> dict[str, Any]:
    """A source's ``class_opinions`` row, written at ``at`` on the source's clock."""
    return {
        'source': source,
        'class_name': class_name,
        'class_id_hint': CLASS_IDS[class_name],
        'outcome': 'matched',
        'analyser_id': SOURCE_ANALYSER[source],
        'created_at': t(at),
    }


def source_opinion(data: Mapping[str, Any]) -> ClassOpinion:
    at = data['created_at']
    seconds = (at - t(0)).total_seconds() if isinstance(at, dt.datetime) else WRITTEN_AT
    return opinion(
        data['source'], data['class_name'], at=seconds, class_id_hint=data['class_id_hint']
    )


class Carried:
    def __init__(self, claims: list[ClaimDraft], rows: list[Mapping[str, Any]]) -> None:
        self.claims = claims
        self.rows = rows


async def carry(
    monkeypatch: pytest.MonkeyPatch,
    claims: Sequence[Claim],
    rows: Sequence[Mapping[str, Any]],
    *,
    class_claim_id: int | None = None,
    holdout: str = 'preserve_union',
    detected: bool = True,
    registry: RegistrySnapshot = REGISTRY,
    names: Mapping[str, str] | None = None,
) -> Carried:
    """What the page writer writes for one source item with these live claims and opinion rows.
    ``registry`` is the source's, and ``names`` maps its present class names to the target's."""
    names = names or {'car': 'car', 'truck': 'truck', 'bus': 'bus'}
    detection = {'detection_key': 1, 'bbox': list(BOX), 'analyser_id': 1, 'created_at': t(0)}
    results: dict[str, list[dict[str, Any]]] = {'class_opinions': [dict(r) for r in rows]}
    if detected:
        results['detections'] = [detection]
    source = item(1, results=results, class_claim_id=class_claim_id, label_source=None)
    source = source.__class__(source.keys, source.state, None, tuple(claims), source.results)
    taken = photo(1, source, rows={}, person_set=frozenset())
    written: list[Mapping[str, Any]] = []

    async def attach(_s: Any, _p: Any, _photos: Any, found: Any, _c: Any, **_kw: Any) -> None:
        for objects in found.values():
            for obj in objects:
                written.extend(obj.results.get('class_opinions', ()))

    async def insert_items(_s: Any, _p: Any, _items: Any) -> dict[str, int]:
        return {}

    async def item_keys_by_crop_id(_s: Any, _p: Any, crop_ids: Any) -> dict[str, int]:
        return dict.fromkeys(crop_ids, TARGET_KEY)

    async def copy_item_counters(_s: Any, _rows: Any) -> None:
        return None

    monkeypatch.setattr(record_copy, 'attach', attach)
    monkeypatch.setattr(record_copy, 'insert_items', insert_items)
    monkeypatch.setattr(record_copy, 'item_keys_by_crop_id', item_keys_by_crop_id)
    monkeypatch.setattr(record_copy.combine_writes, 'copy_item_counters', copy_item_counters)
    ctx = SimpleNamespace(
        target=SimpleNamespace(id=uuid.uuid4(), lock_key=1, slug='target'),
        job_id=uuid.uuid4(),
        sources=(SimpleNamespace(slug='src'),),
        op_ids=(uuid.uuid4(),),
        mapping=mapping('src', **names),
        target_ids=CLASS_IDS,
        source_registries={'src': registry},
        holdout=holdout,
        texts_admitted=True,
        location_policy='store_coarse',
        proposed_analyser=1,
    )
    plan = PagePlan((taken,), (), (), ())
    seen = record_copy._Seen(plan, {})
    page = SimpleNamespace(photos=[taken])
    writer = record_copy._Writer(
        cast('AsyncSession', None),
        cast('record_copy.PageContext', ctx),
        0,
        cast('SourcePage', page),
        seen,
        {},
    )
    writer.tkeys = {taken.photo_key: 1}
    writer.context = cast('FoldContext', None)
    await writer._attach()
    for copy in writer.copies:
        writer._carry(copy)
    work = writer.work[1]
    for write in work.results:
        if write.table == 'class_opinions':
            written.extend(write.rows)
    return Carried(list(work.claims), written)


def fold_in_target(
    carried: Carried,
    *acts: Sequence[ClaimDraft],
    detections: Sequence[DetectionResult] | None = None,
) -> ItemFold:
    """The target item's state after the combine and the ``acts`` a person does there."""
    log = Log(clock=COMBINED_AT)
    log.add(carried.claims)
    for drafts in acts:
        log.add(drafts)
    opinions = [source_opinion(r) for r in carried.rows]
    return folded(inputs(log.claims, detections=detections, opinions=opinions))
