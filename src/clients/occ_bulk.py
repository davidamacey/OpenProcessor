"""Human-write-semantics batch OCC: the read, merge, conditional-bulk loop that retries a 409.

The person index's writer (``src/services/face_identity/person_management.py``) is the caller:
one paged ``_mget`` plus one conditional ``_bulk`` per page, a 409 retried (not skipped) after a
jittered backoff. The single-document and worker-semantics helpers of :mod:`src.clients.occ` are gone
with the curation search path.
"""

from __future__ import annotations

import asyncio
import random
from typing import TYPE_CHECKING, Any, Literal

from opensearchpy.exceptions import (
    ConnectionError as OpenSearchConnectionError,
    OpenSearchException,
    TransportError,
)

from src.clients.occ import OCC_BULK_PAGE_SIZE
from src.core.logging import get_logger
from src.domain.nested_limit import NestedLimitError, guard_write


if TYPE_CHECKING:
    from collections.abc import Callable

    from opensearchpy import AsyncOpenSearch

logger = get_logger(__name__)


BulkFailure = Literal['conflict', 'transport', 'error', 'nested_limit']
"""Why a doc was not written: a 409 that outlasted the retries, a bulk request
that failed as a whole, a non-409 error on the item, or a write refused by the
nested-document limit (:mod:`src.domain.nested_limit`)."""


_TRANSIENT_STATUSES = frozenset({429, 502, 503, 504})


def _is_transient(exc: OpenSearchException) -> bool:
    """Only a failure a later attempt can fix: ``ConnectionError`` (which includes
    ``ConnectionTimeout``) or an overload / gateway status. A 4xx ``RequestError``
    (e.g. ``mapper_parsing_exception``) fails the same way every time."""
    if isinstance(exc, OpenSearchConnectionError):
        return True
    return isinstance(exc, TransportError) and exc.status_code in _TRANSIENT_STATUSES


class BulkWriteError(Exception):
    """A write left items unwritten for a reason that is not a concurrent edit,
    raised only where the caller has no per-item result to carry it (a job or
    recorded operation that reports counts)."""

    def __init__(self, doc_ids: list[str]) -> None:
        self.doc_ids = doc_ids
        super().__init__(f'bulk write failed for {len(doc_ids)} item(s): {doc_ids[:5]}')


WRITE_FAILED = 'write_failed'
"""Per-item reason code on the wire for a doc that was not written and did not conflict."""


def failed_entry(doc_id: str, reason: str = WRITE_FAILED) -> dict[str, str]:
    """The per-item wire entry for an id whose write failed for a reason other than a 409."""
    return {'crop_id': doc_id, 'reason': reason}


def raise_on_failed(failed: list[dict[str, str]]) -> None:
    """For a count-only caller (a job or recorded operation) with no per-item result
    shape: raise :class:`BulkWriteError` when any entry in ``failed`` exists."""
    if failed:
        raise BulkWriteError([entry['crop_id'] for entry in failed])


def _bulk_body(
    index: str, pending: list[tuple[str, dict[str, Any]]], docs: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    body: list[dict[str, Any]] = []
    for doc_id, update_doc in pending:
        doc = docs[doc_id]
        body.append(
            {
                'update': {
                    '_index': index,
                    '_id': doc_id,
                    'if_seq_no': doc['_seq_no'],
                    'if_primary_term': doc['_primary_term'],
                }
            }
        )
        body.append({'doc': update_doc})
    return body


def _item_outcome(doc_id: str, item: dict[str, Any]) -> Literal['written', 'conflict', 'error']:
    action = item.get('update') or {}
    status = action.get('status')
    if status in (200, 201):
        return 'written'
    error = action.get('error') or {}
    if status == 409 or 'version_conflict' in error.get('type', ''):
        return 'conflict'
    logger.warning('curation_occ_update_bulk_item_error', doc_id=doc_id, error=str(error or action))
    return 'error'


def _prepare_page(
    page_ids: list[str],
    docs: dict[str, Any],
    prepare: Callable[[str, dict[str, Any] | None], dict[str, Any] | None],
    on_failed: Callable[[str, dict[str, Any] | None, BulkFailure], None],
    source_excludes: list[str] | None,
) -> list[tuple[str, dict[str, Any]]]:
    """``(id, update)`` for every doc ``prepare`` wants written and the nested-document limit
    allows (:func:`~src.domain.nested_limit.guard_write`); a refused doc fails with
    ``'nested_limit'``."""
    pending: list[tuple[str, dict[str, Any]]] = []
    refused = 0
    for doc_id in page_ids:
        update_doc = prepare(doc_id, docs.get(doc_id))
        if update_doc is None:
            continue
        try:
            update_doc = guard_write(
                doc_id,
                docs[doc_id].get('_source') or {},
                update_doc,
                excludes=source_excludes or (),
            )
        except NestedLimitError:
            refused += 1
            on_failed(doc_id, docs[doc_id], 'nested_limit')
            continue
        pending.append((doc_id, update_doc))
    if refused:
        logger.warning('curation_occ_refused_over_nested_limit', items=refused)
    return pending


_MGET_CHUNK = 256


async def _mget_page(
    client: AsyncOpenSearch,
    index: str,
    ids: list[str],
    *,
    source_includes: list[str] | None,
    source_excludes: list[str] | None,
) -> dict[str, dict[str, Any]]:
    """The found documents of ``ids`` in ``index`` by id, one ``_mget`` per chunk of 256.
    Each hit carries ``_seq_no`` and ``_primary_term`` beside ``_source``, for the conditional
    write; a missing id is absent."""
    source: dict[str, list[str]] = {}
    if source_includes is not None:
        source['includes'] = source_includes
    if source_excludes is not None:
        source['excludes'] = source_excludes
    found: dict[str, dict[str, Any]] = {}
    for start in range(0, len(ids), _MGET_CHUNK):
        chunk: list[dict[str, Any]] = [
            {'_id': i, '_index': index} for i in ids[start : start + _MGET_CHUNK]
        ]
        if source:
            for doc in chunk:
                doc['_source'] = source
        response = await client.mget(body={'docs': chunk})
        found.update({d['_id']: d for d in response.get('docs', []) if d.get('found')})
    return found


async def occ_bulk_rounds(
    client: AsyncOpenSearch,
    *,
    index: str,
    ids: list[str],
    prepare: Callable[[str, dict[str, Any] | None], dict[str, Any] | None],
    on_written: Callable[[str], None],
    on_failed: Callable[[str, dict[str, Any] | None, BulkFailure], None],
    max_retries: int,
    refresh: bool | str = False,
    retry_transport: bool = True,
    source_includes: list[str] | None = None,
    source_excludes: list[str] | None = None,
) -> None:
    """The one paged read-merge-conditional-bulk retry loop every bulk OCC
    writer shares; callers only say what to write and what each outcome means.

    Pages ``ids`` at :data:`~src.clients.occ.OCC_BULK_PAGE_SIZE`, one ``_mget`` +
    one conditional ``_bulk`` per page. Ids that hit a 409 are collected across
    pages and retried (re-mget, re-``prepare``) after a jittered backoff, up to
    ``max_retries`` extra rounds. ``refresh`` rides only on the last bulk call
    of each round.

    ``prepare(doc_id, doc)`` gets the mget hit (``None`` when the doc is gone)
    and returns the partial update to write, or ``None`` when it handled the id
    itself (missing, no-op, invalid) and recorded that outcome. ``on_written``
    fires for each applied update. ``on_failed(doc_id, doc, why)`` fires once
    for an id that will not be written: ``doc`` is the last hit read.
    ``retry_transport`` retries the ids of a bulk request that raised a transient
    error (:func:`_is_transient`); any other error fails them at once.
    """
    pending_ids = list(dict.fromkeys(ids))
    for attempt in range(max_retries + 1):
        if not pending_ids:
            return
        final = attempt == max_retries
        next_round: list[str] = []
        page_starts = list(range(0, len(pending_ids), OCC_BULK_PAGE_SIZE))
        for page_idx, start in enumerate(page_starts):
            page_ids = pending_ids[start : start + OCC_BULK_PAGE_SIZE]
            docs = await _mget_page(
                client,
                index,
                page_ids,
                source_includes=source_includes,
                source_excludes=source_excludes,
            )
            pending = _prepare_page(page_ids, docs, prepare, on_failed, source_excludes)
            if not pending:
                continue

            bulk_body = _bulk_body(index, pending, docs)

            call_refresh = refresh if page_idx == len(page_starts) - 1 else False
            try:
                resp = await client.bulk(body=bulk_body, refresh=call_refresh)
            except OpenSearchException as exc:
                logger.warning('curation_occ_update_bulk_transport_error', error=str(exc))
                for doc_id, _update_doc in pending:
                    if retry_transport and not final and _is_transient(exc):
                        next_round.append(doc_id)
                    else:
                        on_failed(doc_id, docs[doc_id], 'transport')
                continue

            for (doc_id, _update_doc), item in zip(pending, resp.get('items') or [], strict=True):
                outcome = _item_outcome(doc_id, item)
                if outcome == 'written':
                    on_written(doc_id)
                elif outcome == 'conflict' and not final:
                    next_round.append(doc_id)
                else:
                    on_failed(doc_id, docs[doc_id], 'error' if outcome == 'error' else 'conflict')

        pending_ids = next_round
        if pending_ids:
            await asyncio.sleep(0.05 + random.random() * 0.15)


__all__ = [
    'BulkFailure',
    'BulkWriteError',
    'failed_entry',
    'occ_bulk_rounds',
    'raise_on_failed',
]
