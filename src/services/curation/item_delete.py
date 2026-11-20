"""Delete documents (and an item's derived crop file) only if they are still
deletable when the delete happens.

Curation never deletes in normal operation; the callers are import undo
(items and images the import created), and the ``detect`` reprocess scope
(an unlocked machine item a re-run no longer finds). Each decides on a
snapshot taken earlier, and a human can edit in between, so this is the one
place a delete is made: it re-reads every document fresh, asks the caller's
``deletable`` predicate about the fresh source, and deletes with
``if_seq_no`` / ``if_primary_term`` so an edit that lands after the re-read
turns the delete into a conflict that is re-read, never a lost edit.

An images doc lists its items (``item_ids``, :mod:`src.domain.image_completeness`) and an image
whose items were removed on purpose must never look incomplete, so before an item is deleted its
id is taken off the owning images doc's list (one bulk OCC update for all images of a round).
This is the only place items are deleted, so it is the only place that keeps the lists true.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from opensearchpy.exceptions import OpenSearchException

from src.clients import photo_path
from src.config.curation_accessors import images_index, items_index
from src.config.env import EnvError
from src.config.project_context import current_project_key
from src.core.logging import get_logger
from src.domain import derived_keys
from src.services.curation.image_completeness import forget_items
from src.services.curation.image_counts_refresh import enqueue_image_counts
from src.services.embedding_spaces.readers import vector_source_excludes
from src.services.near_duplicates import content_key, pending as near_dup_pending


if TYPE_CHECKING:
    from opensearchpy import AsyncOpenSearch

logger = get_logger(__name__)

_BULK_PAGE = 500
_MAX_ROUNDS = 4

Deletable = Callable[[str, dict[str, Any]], Awaitable[bool]]


def _near_dup_level(index: str) -> str:
    """The near-duplicate level of the bound project's images or items index (fail closed)."""
    if index == images_index():
        return 'image'
    if index == items_index():
        return 'item'
    msg = f'index {index!r} is not an images or items index of the bound project'
    raise ValueError(msg)


"""Called with a document's id and fresh ``_source``; ``True`` keeps it on the
delete list. Async so a predicate may consult the index (an image is only
deletable while no item stands on it)."""


async def delete_items(
    opensearch: AsyncOpenSearch,
    ids: list[str],
    *,
    items_index: str,
    deletable: Deletable,
) -> dict[str, Any]:
    """Delete each of ``ids`` from ``items_index`` that is still
    ``deletable`` at write time. Returns ``{'deleted': int, 'skipped':
    [id], 'errors': [{crop_id, error}]}``.

    A document that is already gone counts as deleted (the goal is
    "absent"). A document the predicate rejects, or one that keeps changing
    under every retry, is ``skipped`` (the human edit wins). Any other bulk
    failure is reported per id, never swallowed.
    """
    deleted = gone = 0
    skipped: list[str] = []
    errors: list[dict[str, Any]] = []
    for start in range(0, len(ids), _BULK_PAGE):
        pending = ids[start : start + _BULK_PAGE]
        for _ in range(_MAX_ROUNDS):
            if not pending:
                break
            done, missing, conflicted = await _delete_round(
                opensearch, pending, items_index, deletable, skipped, errors
            )
            deleted += done
            gone += missing
            pending = conflicted
        skipped.extend(pending)
    return {'deleted': deleted, 'gone': gone, 'skipped': skipped, 'errors': errors}


async def _fresh(
    opensearch: AsyncOpenSearch, index: str, ids: list[str]
) -> dict[str, tuple[dict[str, Any], int, int]]:
    resp = await opensearch.mget(
        body={'docs': [{'_id': i, '_index': index} for i in ids]},
        _source_excludes=await vector_source_excludes(),
    )
    return {
        d['_id']: (d.get('_source') or {}, int(d['_seq_no']), int(d['_primary_term']))
        for d in resp.get('docs') or []
        if d.get('found')
    }


async def _delete_round(
    opensearch: AsyncOpenSearch,
    page: list[str],
    index: str,
    deletable: Deletable,
    skipped: list[str],
    errors: list[dict[str, Any]],
) -> tuple[int, int, list[str]]:
    """One re-read + conditional bulk delete. Returns ``(deleted, already
    gone, ids that hit a version conflict and need another round)``."""
    try:
        fresh = await _fresh(opensearch, index, page)
    except OpenSearchException as exc:
        errors.extend({'crop_id': cid, 'error': str(exc)} for cid in page)
        return 0, 0, []
    deleted = gone = 0
    body: list[dict[str, Any]] = []
    targets: list[str] = []
    for cid in page:
        if cid not in fresh:
            gone += 1
            continue
        source, seq_no, term = fresh[cid]
        if not await deletable(cid, source):
            skipped.append(cid)
            continue
        targets.append(cid)
        body.append(
            {'delete': {'_index': index, '_id': cid, 'if_seq_no': seq_no, 'if_primary_term': term}}
        )
    if not body:
        return deleted, gone, []
    try:
        level = _near_dup_level(index)
        await near_dup_pending.enqueue_pending_bound(level, targets, 'deleted')
        if level == 'item':
            # The images docs list their items; a listed item is never deleted first (a crash in
            # between leaves an unlisted extra item, which keeps every list true).
            by_image: dict[str, list[str]] = {}
            for cid in targets:
                by_image.setdefault(str(fresh[cid][0].get('image_id') or ''), []).append(cid)
            by_image.pop('', None)
            await forget_items(opensearch, images_index(), by_image)
        resp = await opensearch.bulk(body=body, refresh=False)
    except Exception as exc:
        errors.extend({'crop_id': cid, 'error': str(exc)} for cid in targets)
        return deleted, gone, []
    conflicted: list[str] = []
    removed: list[str] = []
    for cid, item in zip(targets, resp.get('items') or [], strict=False):
        result = item.get('delete') or {}
        status = int(result.get('status', 0))
        if status in (200, 404):
            deleted += 1
            removed.append(cid)
        elif status == 409:
            conflicted.append(cid)
        else:
            errors.append({'crop_id': cid, 'error': str(result.get('error') or status)})
    if level == 'image':
        await content_key.release_bound(removed)
    else:
        await _forget_crop_files(removed, fresh, errors)
        await enqueue_image_counts(
            opensearch,
            (fresh[cid][0].get('image_id') or '' for cid in removed if cid in fresh),
        )
    return deleted, gone, conflicted


def _box_ids(
    removed: list[str], fresh: dict[str, tuple[dict[str, Any], int, int]]
) -> list[tuple[str, str, str]]:
    """``(image id, box id, crop id)`` of each removed item that can have crop files. An item with
    no box or no photo id of the wire form never had a derived file."""
    rows: list[tuple[str, str, str]] = []
    for cid in removed:
        source = fresh[cid][0]
        try:
            image_id = derived_keys.check_image_id(str(source.get('image_id') or ''))
            rows.append((image_id, derived_keys.box_id(source.get('bbox_norm') or ()), cid))
        except ValueError:
            continue
    return rows


async def _forget_crop_files(
    removed: list[str],
    fresh: dict[str, tuple[dict[str, Any], int, int]],
    errors: list[dict[str, Any]],
) -> None:
    """Erase every crop file (plain, padded, sized) of each removed item's box, in calls of at most
    512 boxes. A failed call is an ``errors`` entry for each item of that call; the items stay
    deleted."""
    rows = _box_ids(removed, fresh)
    for start in range(0, len(rows), photo_path.MAX_ITEMS):
        batch = rows[start : start + photo_path.MAX_ITEMS]
        boxes: dict[str, list[str]] = {}
        for image_id, box_id, _cid in batch:
            boxes.setdefault(image_id, []).append(box_id)
        try:
            front = photo_path.get_photo_path_client()
            await front.forget_derived(current_project_key(), boxes=boxes)
        except (
            photo_path.PhotoPathCallError,
            photo_path.PhotoPathUnavailableError,
            EnvError,
        ) as exc:
            logger.warning('forget_derived_failed', items=len(batch), error=str(exc))
            errors.extend({'crop_id': cid, 'error': str(exc)} for _i, _n, cid in batch)


__all__ = ['Deletable', 'delete_items']
