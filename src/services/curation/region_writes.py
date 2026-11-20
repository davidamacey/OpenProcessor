"""Run a person's region edits through the human-act service (15c section 3, 15a 3.2 and 7).

``PUT /crops/{id}/regions``, ``PUT /crops/batch_regions``, ``PATCH /crops/{id}/regions/{box_id}``,
``POST /regions/batch_box_state``, ``PATCH /crops/{id}/region_meta`` and ``POST
/regions/batch_status`` each write one operation of claims. The builders are in
:mod:`src.services.curation.region_box_edits`; this module opens the operation, runs it
(:func:`~src.services.record.human.run_one` for one item, whole in one transaction, so a refusal
leaves no operation behind; :func:`~src.services.record.human.run_act` for a batch, in chunks),
turns a refusal into the response the route answers, and refreshes the box vectors once the claims
have committed. A stale ``expected_region_revision`` is a 409 carrying the current item.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_id
from src.core.exceptions import RequestRejectedError
from src.domain.region_boxes import RegionBoxWriteError
from src.services.curation.label_undo import item_by_id, items_by_ids
from src.services.curation.region_box_edits import RegionRevisionConflictError
from src.services.curation.region_box_refresh import refresh_box_embeddings
from src.services.curation.region_rows import as_row
from src.services.record.human import Act, run_act, run_one


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.record.human import Builder, Seen

type MakeBuilder = Callable[[str], Builder]
"""The act's builder for the operation's id."""


@dataclass(frozen=True)
class OneWrite:
    item: dict[str, Any]
    """The stored item as the record serves it after the write."""
    vector_refresh: dict[str, int]


@dataclass
class BatchWrite:
    updated: int = 0
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    invalid: list[dict[str, Any]] = field(default_factory=list)
    items: list[dict[str, Any]] = field(default_factory=list)
    vector_refresh: dict[str, int] = field(default_factory=lambda: {'embedded': 0, 'pending': 0})

    def as_response(self) -> dict[str, Any]:
        """The body of a batch route; a default instance is the answer for a batch that names nothing."""
        return {
            'updated': self.updated,
            'conflicts': self.conflicts,
            'invalid': self.invalid,
            'items': self.items,
            'vector_refresh': self.vector_refresh,
        }


def _not_found(crop_id: str) -> RequestRejectedError:
    return RequestRejectedError(404, f'crop not found: {crop_id}')


def conflict_detail(item: dict[str, Any]) -> dict[str, Any]:
    """The body of a stale-revision answer: the item as it is now, so the editor can reconcile."""
    return {
        'error': 'region_conflict',
        'current_region_revision': int(item.get('region_revision') or 0),
        'current_box_ids': [b['box_id'] for b in item.get('region_boxes') or []],
        'item': item,
    }


async def write_one(
    crop_id: str, *, kind: str, writer: str, params: Mapping[str, Any], make: MakeBuilder
) -> OneWrite:
    """One person's act on one item. Raises :class:`~src.core.exceptions.RequestRejectedError`: 404
    for an item that does not exist, 409 ``region_conflict`` for a stale revision, 422 for an edit
    the box rules refuse. An edit that changes nothing is answered with the item as it is."""

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        return make(op_id)

    try:
        written = await run_one(
            current_project_id(),
            crop_id,
            kind=kind,
            created_by=writer,
            params=params,
            build_for=build_for,
        )
    except RegionRevisionConflictError as exc:
        raise RequestRejectedError(409, conflict_detail(await item_by_id(crop_id))) from exc
    except RegionBoxWriteError as exc:
        raise RequestRejectedError(422, str(exc)) from exc
    if written.status == 'missing':
        raise _not_found(crop_id)
    refreshed = await refresh_box_embeddings([crop_id]) if written.status == 'written' else {}
    return OneWrite(await item_by_id(crop_id), {'embedded': 0, 'pending': 0, **refreshed})


@dataclass
class _Refused:
    """What a batch's builder refused, collected while it runs under the item locks."""

    invalid: dict[str, str] = field(default_factory=dict)
    stale: dict[str, int] = field(default_factory=dict)


def _collecting(build: Builder, refused: _Refused) -> Builder:
    """``build`` that records a refusal and skips the item instead of failing the chunk."""

    def inner(seen: Seen) -> Act:
        crop_id = seen.view.crop_id
        try:
            return build(seen)
        except RegionBoxWriteError as exc:
            refused.invalid[crop_id] = str(exc)
        except RegionRevisionConflictError as exc:
            refused.stale[crop_id] = exc.current
        return Act()

    return inner


async def write_batch(
    crop_ids: Sequence[str],
    *,
    kind: str,
    writer: str,
    params: Mapping[str, Any],
    make: MakeBuilder,
    box_ids_by_crop: Mapping[str, Sequence[str]] | None = None,
) -> BatchWrite:
    """One operation over many items. ``box_ids_by_crop`` makes one row per named box (a per-box
    write); without it a row is the item. An item the box rules refuse is ``invalid``, a stale one
    or one that no longer exists is a ``conflict``; neither stops the others."""
    refused = _Refused()

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        return _collecting(make(op_id), refused)

    done = await run_act(
        current_project_id(),
        crop_ids,
        kind=kind,
        created_by=writer,
        params=params,
        build_for=build_for,
        ranked=False,
    )
    out = BatchWrite(updated=len(done.written))
    out.invalid = [{'crop_id': c, 'detail': d} for c, d in refused.invalid.items()]
    current = {i['crop_id']: i for i in await items_by_ids([*done.written, *refused.stale])}
    out.conflicts = [
        *({'crop_id': c, 'current_source': None} for c in done.missing),
        *({'crop_id': c, **conflict_detail(current[c])} for c in refused.stale if c in current),
    ]
    for crop_id in done.written:
        item = current[crop_id]
        boxes = (box_ids_by_crop or {}).get(crop_id)
        if boxes:
            out.items.extend(as_row(item, b) for b in boxes)
        else:
            out.items.append(as_row(item, None))
    out.vector_refresh = {
        'embedded': 0,
        'pending': 0,
        **await refresh_box_embeddings(done.written),
    }
    return out


__all__ = [
    'BatchWrite',
    'MakeBuilder',
    'OneWrite',
    'conflict_detail',
    'write_batch',
    'write_one',
]
