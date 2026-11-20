"""Test-holdout selection + persistence — the single canonical implementation.

This module resolves a class of bug where a service had two divergent
implementations of "which validated crops become the permanent test
holdout": one endpoint doing random per-(class_id, source) sampling seeded
by a request param, and a separate offline promotion script doing
SHA1-of-``crop_id`` deterministic ordering per ``class_id`` with a
``max(5, ...)`` floor.

The decision was to keep exactly one algorithm: the SHA1-deterministic one,
because it needs no seed to reproduce and guarantees every covered class
gets at least :data:`MIN_TEST_PER_CLASS` held-out crops. This module is that
one implementation. ``src.services.curation.holdout_freeze.freeze_test_holdout`` and
any offline promotion tooling should both call :func:`select_test_holdout`
rather than reimplementing the sampling.

Freezing is high blast radius and permanent (crops never return to the
trainable pool), so every freeze also leaves a durable, auditable record: a
``holdout_freezes`` row (``src/db/repos/records.py``) and a snapshot blob of the
frozen crop-id list behind the storage seam (:func:`write_freeze_snapshot`), so a
bad freeze can be diagnosed and reverted from the recorded list.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from src.clients.storage.roots import build_rooted_store
from src.config.project_context import current_project, current_project_id
from src.config.storage import storage_root_paths
from src.db.repos.records import HoldoutFreezeRow, forget_holdout_freeze, freeze_holdout
from src.db.session import project_tx
from src.domain.storage_keys import make_key
from src.services.curation.dataset_thresholds import MIN_TEST_CROPS_PER_CLASS


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


# Every class that appears in the cohort gets at least this many crops held
# out (or all of them, if the class has fewer than this many validated
# crops) — see Appendix C Decision 1.
MIN_TEST_PER_CLASS = MIN_TEST_CROPS_PER_CLASS

FreezeKind = Literal['curated', 'import']
# Where an import freeze's snapshots live, under the project's holdout area.
IMPORT_FREEZE_DIR = 'imports'


def select_test_holdout(
    crop_ids_by_class: dict[Any, list[str]],
    *,
    fraction: float = 0.2,
) -> tuple[list[str], dict[str, int]]:
    """Deterministic per-class stratified sample.

    For each ``class_id`` bucket, sort the candidate ``crop_id``\\ s by
    ``sha1(crop_id)`` and take ``max(MIN_TEST_PER_CLASS, round(len *
    fraction))``, capped at the bucket size. Purely deterministic — the
    same cohort always produces the same selection and the same sha, with
    no seed to record or lose.

    Args:
        crop_ids_by_class: ``class_id -> [crop_id, ...]`` for the eligible
            cohort (already filtered to ``class_validated=true AND
            class_source='human'`` by the caller).
        fraction: target holdout fraction per class, e.g. ``0.2`` for 20%.

    Returns:
        ``(chosen_crop_ids, per_class_counts)`` — ``chosen_crop_ids`` is
        sorted for determinism; ``per_class_counts`` maps ``str(class_id)``
        to the number chosen from that class.
    """
    chosen: list[str] = []
    per_class: dict[str, int] = {}
    for class_id, crop_ids in crop_ids_by_class.items():
        unique_ids = sorted({cid for cid in crop_ids if cid})
        if not unique_ids:
            continue
        # usedforsecurity=False: sha1 here is a deterministic shuffle key,
        # not a security boundary -- silences bandit B324.
        ordered = sorted(
            unique_ids,
            key=lambda cid: hashlib.sha1(cid.encode('utf-8'), usedforsecurity=False).hexdigest(),
        )
        n = max(MIN_TEST_PER_CLASS, round(len(ordered) * fraction))
        n = min(n, len(ordered))
        sample = ordered[:n]
        chosen.extend(sample)
        per_class[str(class_id)] = len(sample)
    return sorted(chosen), per_class


def compute_holdout_sha(crop_ids: list[str]) -> str:
    """``sha256`` over the newline-joined, sorted crop-id list.

    Sorting first makes the digest independent of iteration order.
    """
    return hashlib.sha256('\n'.join(sorted(crop_ids)).encode('utf-8')).hexdigest()


def write_freeze_snapshot(
    *,
    crop_ids: list[str],
    sha: str,
    cohort_spec: dict[str, Any],
    per_class_counts: dict[str, int],
    kind: FreezeKind = 'curated',
) -> str:
    """Write the snapshot blob of a freeze and return its storage key.

    ``projects/<slug>/holdout/<timestamp>.json`` for a curated freeze, under
    ``holdout/imports/`` for an import's or a combine's. Without it ``test_holdout_sha`` in the
    API response is a number nobody can verify or use to revert a bad freeze.
    """
    now = datetime.now(UTC)
    record = {
        'kind': kind,
        'frozen_at': now.isoformat(),
        'test_holdout_sha': sha,
        'n_frozen': len(crop_ids),
        'cohort_spec': cohort_spec,
        'per_class_counts': per_class_counts,
        'crop_ids': sorted(crop_ids),
    }
    name = f'{now.strftime("%Y%m%dT%H%M%S%fZ")}.json'
    slug = current_project().record.slug
    key = (
        make_key('projects', slug, 'holdout', IMPORT_FREEZE_DIR, name)
        if kind == 'import'
        else make_key('projects', slug, 'holdout', name)
    )
    build_rooted_store(storage_root_paths()).write_atomic(
        key, json.dumps(record, indent=2).encode('utf-8')
    )
    return key


async def record_standing_freeze(
    session: AsyncSession,
    *,
    crop_ids: list[str],
    cohort_spec: dict[str, Any],
    per_class_counts: dict[str, int],
    source: str,
    frozen_by: str,
) -> HoldoutFreezeRow:
    """Record a freeze that is not the project's curated split (an import's or a combine's).

    Writes the snapshot, then the ``holdout_freezes`` row with ``make_current=False``, so the
    curated freeze stays current. A database error propagates: nothing is recorded.
    """
    key = await asyncio.to_thread(
        write_freeze_snapshot,
        crop_ids=crop_ids,
        sha=compute_holdout_sha(crop_ids),
        cohort_spec=cohort_spec,
        per_class_counts=per_class_counts,
        kind='import',
    )
    project_id = current_project_id()
    async with project_tx(session, project_id):
        return await freeze_holdout(
            session,
            project_id,
            source=source,
            item_count=len(crop_ids),
            frozen_by=frozen_by,
            snapshot_storage_key=key,
            make_current=False,
        )


async def forget_freeze(session: AsyncSession, freeze_id: uuid.UUID) -> bool:
    """Drop the row of an undone import freeze (its items are no longer held out).

    The current freeze is never dropped; the snapshot blob stays as history. Returns whether a
    row was removed.
    """
    project_id = current_project_id()
    async with project_tx(session, project_id):
        return await forget_holdout_freeze(session, project_id, freeze_id)
