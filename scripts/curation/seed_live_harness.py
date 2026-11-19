"""Seed the live write-path verification harness with deterministic data.

Run against the throwaway stack in ``docker/test/compose.yml`` (never a real
deployment — every index it touches must carry the ``verify_`` prefix, and the
script refuses to run otherwise).

What it creates
---------------
1. Every curation index, through the application's own
   :func:`src.services.curation.index_bootstrap.ensure_indexes` — that chains
   ``create_curation_indexes`` plus the ``ensure_*`` migrations in the
   right order. Hand-rolling the mappings here would mean testing a schema the
   product never produces.
2. Eight classes through :meth:`ClassRegistry.ensure_class`, recorded in
   PostgreSQL — before any item doc, since the label endpoints reject an
   unknown class id.
3. ~490 item documents with ``_id == crop_id`` (every OCC path addresses by
   doc id): one serving-partition cluster per cohort, plus unassigned noise
   and excluded items.
4. Non-degenerate embeddings: each intended sub-cluster gets a random unit
   centroid, and its members are ``centroid + N(0, sigma)`` re-normalized to
   unit length. ``sigma`` is scaled as ``0.15 / sqrt(dim)`` so the *noise
   vector* has norm ~0.15 against a unit centroid regardless of
   dimensionality — with a flat 0.15 per component a 1024-d noise vector
   would have norm ~4.8 and swamp the centroid, collapsing every group into
   mutual near-orthogonality and making the refine assertions pass
   vacuously for the opposite reason.
5. A small solid-colour JPEG per source image, so the thumbnail/region-crop
   routes (and the VLM label path, which crops real pixels) have something
   real to read.
6. A serving item partition: one cluster per placed cohort, recorded, activated
   and projected onto the items by the product's own clustering services (the
   path ``tests/curation/serving_partition.py`` uses), so ``cluster_uid`` is
   written by the projection and never by this script.

Determinism: one fixed RNG seed, one fixed id scheme. Re-running with
``--wipe`` reproduces byte-identical cohorts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from opensearchpy.exceptions import OpenSearchException


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config.region_state import RegionStatus
from src.db.engine import run_with_engine
from src.domain.embedding_spaces import LEGACY_ITEM_VECTOR_FIELD
from src.services.curation.region_class import ensure_region_class
from src.services.projects.guard import make_script_opensearch
from src.services.projects.script_binding import add_project_argument, bind_script_project


RANDOM_SEED = 1337
NOISE_NORM = 0.15

# Class names are deliberately generic shipping-domain slugs matching the
# built-in prompt pack's vocabulary, so the fake VLM's fixed answer resolves.
CLASS_NAMES = (
    'box',
    'envelope',
    'tube',
    'crate',
    'pallet',
    'drum',
    'sack',
    'canister',
)

N_IMAGES = 60
SEED_SOURCE = 'verify_src'


@dataclass(frozen=True)
class Cohort:
    """One seeded group of item docs sharing a partition cluster and label shape."""

    prefix: str
    size: int
    subgroups: int
    # ``class_plan`` maps a member index onto (class_id, class_source,
    # class_validated). None means "unlabeled candidate".
    class_id: int | None = None
    class_source: str | None = None
    class_validated: bool = False
    # Secondary class mixed in to drive label agreement below a pure cluster's.
    minority_class_id: int | None = None
    minority_count: int = 0
    excluded: bool = False
    # '' for no region, else a RegionStatus member (see region_state.py).
    region: str = ''
    # True: the cohort is one cluster of the serving partition; False: its items are
    # unassigned members (an excluded cohort is no member at all).
    placed: bool = True


# The cohort table IS the test fixture contract — every scenario in
# tests/live/ addresses one of these prefixes. Keep the comments accurate.
COHORTS: tuple[Cohort, ...] = (
    # Pure cluster: half human-validated and half unvalidated secondary-model rows.
    Cohort('cls0', 40, 3, class_id=0, class_source='secondary_model', class_validated=False),
    # 60/40 class mix -> label agreement 0.6. Also the labels-scenario cohort
    # (secondary-sourced rows are never part of the human holdout cohort).
    Cohort(
        'cls1',
        40,
        2,
        class_id=1,
        class_source='secondary_model',
        class_validated=False,
        minority_class_id=2,
        minority_count=16,
    ),
    # Human-validated class clusters -> the holdout-freeze cohort.
    Cohort('cls2', 40, 2, class_id=2, class_source='human', class_validated=True),
    Cohort('cls3', 40, 2, class_id=3, class_source='human', class_validated=True),
    Cohort('cls4', 40, 2, class_id=4, class_source='human', class_validated=True),
    Cohort('cls5', 40, 2, class_id=5, class_source='human', class_validated=True),
    Cohort('cls6', 20, 1, class_id=6, class_source='human', class_validated=True),
    # Merge-target cohort: never human-validated, so it never acquires a
    # frozen holdout row and stays mergeable.
    Cohort('cls7', 20, 1, class_id=7, class_source='secondary_model', class_validated=False),
    # Unlabeled clusters.
    Cohort('cnd10000', 30, 3),
    Cohort('cnd10001', 20, 2),
    Cohort('cnd10002', 15, 1),
    # Region-of-interest cohorts (own cluster so they never skew a labeled
    # cluster's agreement).
    Cohort('rgn', 40, 2, region=RegionStatus.DETECTED),
    Cohort('rgnfp', 12, 1, region=RegionStatus.FALSE_POSITIVE, placed=False),
    # Unassigned noise and excluded items.
    Cohort('noise', 80, 8, placed=False),
    Cohort('excl', 15, 1, excluded=True, placed=False),
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _fail(message: str) -> None:
    print(f'FATAL: {message}')
    raise SystemExit(2)


def _assert_verify_scoped(cfg: Any) -> None:
    """Refuse to touch anything that is not a `verify_`-prefixed index."""
    names = {
        'images_index': cfg.images_index,
        'items_index': cfg.items_index,
    }
    bad = {k: v for k, v in names.items() if not v.startswith('verify_')}
    if bad:
        _fail(
            'refusing to seed: these configured index names lack the '
            f'`verify_` prefix: {bad}. Set OP_PROJECT_INDEX_PREFIX=verify_prj_ first.'
        )


def _unit_vectors(rng: Any, count: int, dim: int) -> Any:
    import numpy as np

    vecs = rng.normal(size=(count, dim))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs.astype('float32')


def _members_around(rng: Any, centroid: Any, count: int, dim: int) -> Any:
    """``count`` unit vectors scattered tightly around ``centroid``."""
    import numpy as np

    sigma = NOISE_NORM / math.sqrt(dim)
    members = centroid[None, :] + rng.normal(scale=sigma, size=(count, dim))
    members /= np.linalg.norm(members, axis=1, keepdims=True)
    return members.astype('float32')


def _round_vec(vec: Any) -> list[float]:
    return [round(float(v), 5) for v in vec]


def _write_images(source_root: Path, count: int) -> list[dict[str, Any]]:
    """Write ``count`` tiny solid-colour JPEGs; return their image docs."""
    from PIL import Image

    source_root.mkdir(parents=True, exist_ok=True)
    docs: list[dict[str, Any]] = []
    for i in range(count):
        name = f'img_{i:03d}.jpg'
        path = source_root / name
        colour = (37 * i % 256, 91 * i % 256, 151 * i % 256)
        Image.new('RGB', (96, 96), colour).save(path, format='JPEG', quality=80)
        docs.append(
            {
                'image_id': f'{i:032x}',
                'image_path': str(path),
                'source': SEED_SOURCE,
                'width': 96,
                'height': 96,
                'imohash': f'{i:032x}',
                'indexed_at': _utc_now().isoformat(),
            }
        )
    return docs


def _bbox_for(index: int) -> list[float]:
    """A small, always-valid normalized bbox that varies per item."""
    x1 = 0.05 + (index % 5) * 0.12
    y1 = 0.05 + (index % 7) * 0.09
    return [round(x1, 4), round(y1, 4), round(x1 + 0.22, 4), round(y1 + 0.18, 4)]


def _region_bbox_for(index: int) -> list[float]:
    x1 = 0.30 + (index % 4) * 0.08
    y1 = 0.40 + (index % 3) * 0.07
    return [round(x1, 4), round(y1, 4), round(x1 + 0.10, 4), round(y1 + 0.06, 4)]


def _region_fields(
    fields: Any,
    region: str,
    *,
    global_index: int,
    vector: Any,
    now: datetime,
) -> dict[str, Any]:
    """The region side of a seeded item: a list of one to three boxes, each
    with its own embedding (a false-positive cohort item holds one
    false_positive box)."""
    import numpy as np

    from src.domain.region_boxes import RegionBox, boxes_write_fields
    from src.services.curation.region_box_embeddings import entry_for

    is_fp = region == RegionStatus.FALSE_POSITIVE
    n_boxes = 1 if is_fp else 1 + (global_index % 3)
    boxes: list[RegionBox] = []
    embeddings: list[dict[str, Any]] = []
    for k in range(n_boxes):
        box_id = f'b{k + 1}'
        bbox = _region_bbox_for(global_index + k * 5)
        boxes.append(
            RegionBox(
                box_id=box_id,
                bbox_norm=tuple(bbox),  # type: ignore[arg-type]
                state=RegionStatus.FALSE_POSITIVE.value if is_fp else 'accepted',
                score=round(0.35 + ((global_index + k) % 60) / 100.0, 3),
                detector='fake_detector',
                detector_version='1',
                source='detector',
                detected_at=now.isoformat(),
            )
        )
        embeddings.append(entry_for(boxes[-1], _round_vec(np.roll(vector, k) if k else vector)))
    return {
        **boxes_write_fields(boxes, current_src={}),
        fields.box_embeddings: embeddings,
        fields.detector_chain: ['fake_detector:hit'],
        fields.detected_at: now.isoformat(),
        fields.validated: False,
        fields.status: RegionStatus.FALSE_POSITIVE if is_fp else RegionStatus.DETECTED,
        fields.verified: not is_fp,
    }


def _build_items(
    cfg: Any,
    fields: Any,
    image_docs: list[dict[str, Any]],
    registry_ids: dict[str, int],
) -> list[dict[str, Any]]:
    """Materialize every item doc, deterministically.

    A cohort names its class by slot in ``CLASS_NAMES``; the stored ``class_id`` is the id the
    registry gave that name (the region class is seeded first, so the slot is not the id).
    """
    import numpy as np

    rng = np.random.default_rng(RANDOM_SEED)
    item_dim = cfg.encoder_embedding_dim
    region_dim = cfg.encoder_embedding_dim

    now = _utc_now()
    docs: list[dict[str, Any]] = []
    global_index = 0

    for cohort in COHORTS:
        centroids = _unit_vectors(rng, cohort.subgroups, item_dim)
        region_centroids = _unit_vectors(rng, max(cohort.subgroups, 1), region_dim)
        per_group = [cohort.size // cohort.subgroups] * cohort.subgroups
        for i in range(cohort.size - sum(per_group)):
            per_group[i] += 1

        member_index = 0
        for group_idx, group_size in enumerate(per_group):
            vectors = _members_around(rng, centroids[group_idx], group_size, item_dim)
            region_vectors = _members_around(
                rng, region_centroids[group_idx], group_size, region_dim
            )
            for local_idx in range(group_size):
                crop_id = f'{cohort.prefix}_{member_index:04d}'
                image = image_docs[global_index % len(image_docs)]
                is_minority = (
                    cohort.minority_class_id is not None and member_index < cohort.minority_count
                )
                class_id = cohort.minority_class_id if is_minority else cohort.class_id
                class_name = CLASS_NAMES[class_id] if class_id is not None else None
                class_id = registry_ids[class_name] if class_name is not None else None
                # Half of the pure class cluster is a settled human label.
                validated = cohort.class_validated
                class_source = cohort.class_source
                if cohort.prefix == 'cls0' and member_index % 5 < 2:
                    validated = True
                    class_source = 'human'

                doc: dict[str, Any] = {
                    'crop_id': crop_id,
                    'image_id': image['image_id'],
                    'image_path': image['image_path'],
                    'source': SEED_SOURCE,
                    'request_id': 'seed',
                    'bbox_norm': _bbox_for(global_index),
                    'class_id': class_id,
                    'class_name': class_name,
                    'class_source': class_source,
                    'class_validated': bool(validated),
                    'label_source': 'human' if class_source == 'human' else class_source,
                    'confidence': round(0.45 + (global_index % 50) / 100.0, 3),
                    'crop_area_norm': round(0.04 + (global_index % 17) / 100.0, 4),
                    'crop_rank_in_image': 1 + (global_index % 3),
                    'blur_lap_var': round(20.0 + (global_index % 40), 3),
                    'blur_lap_ratio': round(0.3 + (global_index % 60) / 100.0, 3),
                    'test_holdout': False,
                    'class_excluded': cohort.excluded,
                    # Stored probe predictions so the review-queue sorting and
                    # the mistakenness scorer need no model at all.
                    'probe_pred_class': class_name or CLASS_NAMES[global_index % 8],
                    'probe_pred_entropy': round(0.05 + (global_index % 90) / 100.0, 4),
                    'probe_pred_confidence': round(0.99 - (global_index % 90) / 100.0, 4),
                    'probe_pred_margin': round(0.02 + (global_index % 50) / 100.0, 4),
                    'probe_disagreement': global_index % 11 == 0,
                    'probe_model_version': 'seed-probe-v1',
                    'probe_scored_at': now.isoformat(),
                    LEGACY_ITEM_VECTOR_FIELD: _round_vec(vectors[local_idx]),
                    'created_at': (now - timedelta(minutes=global_index)).isoformat(),
                    'updated_at': (now - timedelta(minutes=global_index)).isoformat(),
                }
                if cohort.excluded:
                    doc['excluded_at'] = now.isoformat()
                    doc['excluded_by'] = 'seed'
                    doc['excluded_reason'] = 'ignore'
                if cohort.region:
                    doc.update(
                        _region_fields(
                            fields,
                            cohort.region,
                            global_index=global_index,
                            vector=region_vectors[local_idx],
                            now=now,
                        )
                    )
                docs.append(doc)
                member_index += 1
                global_index += 1
    return docs


async def _bulk(client: Any, index: str, docs: list[dict[str, Any]], id_key: str) -> None:
    chunk = 200
    for start in range(0, len(docs), chunk):
        body: list[dict[str, Any]] = []
        for doc in docs[start : start + chunk]:
            body.append({'index': {'_index': index, '_id': doc[id_key]}})
            body.append(doc)
        resp = await client.bulk(body=body, refresh=False)
        if resp.get('errors'):
            first = next(
                (
                    item
                    for item in resp.get('items', [])
                    if any('error' in v for v in item.values())
                ),
                None,
            )
            _fail(f'bulk index into {index} reported errors, first: {json.dumps(first)[:600]}')
    await client.indices.refresh(index=index)


async def _serve_partition(client: Any, docs: list[dict[str, Any]]) -> int:
    """Record, activate and project the item partition; returns the placed item count."""
    from src.config.curation_accessors import items_index
    from src.config.project_context import current_project_id
    from src.db.session import async_session_factory, project_tx
    from src.domain.embedding_spaces import Target
    from src.services.clustering.activation import activate, get_activation
    from src.services.clustering.partitions import (
        PartitionMember,
        PartitionSpace,
        mint_uids,
        record_partition,
    )
    from src.services.clustering.projection import project_partition
    from src.services.embedding_spaces.resolve import embedding_space

    by_prefix = {c.prefix: c for c in COHORTS}
    placed_prefixes = [c.prefix for c in COHORTS if c.placed]
    project = current_project_id()
    space = await embedding_space(Target.ITEM)
    async with async_session_factory()() as session, project_tx(session, project):
        uids = dict(
            zip(placed_prefixes, await mint_uids(session, len(placed_prefixes)), strict=True)
        )
        members = []
        for doc in docs:
            cohort = by_prefix[str(doc['crop_id']).rsplit('_', 1)[0]]
            if cohort.excluded:
                continue
            uid = uids.get(cohort.prefix)
            members.append(
                PartitionMember(doc['crop_id'], uid, 'assigned' if uid else 'unassigned')
            )
        partition = await record_partition(
            session,
            project=project,
            target='item',
            level='class',
            space=PartitionSpace.of(space),
            method='ivf',
            params={},
            members=members,
        )
        # A re-seed (--wipe clears OpenSearch, not PostgreSQL) replaces the serving partition.
        current = await get_activation(
            session,
            project=project,
            target='item',
            level='class',
            embedding_field=space.vector_field,
        )
        await activate(
            session,
            project=project,
            partition_id=partition,
            expected_serving=current.serving_partition_id if current else None,
            expected_revision=current.revision if current else None,
            by='seed_live_harness',
        )
        result = await project_partition(
            session,
            client,
            project=project,
            partition_id=partition,
            index=items_index(),
            target='item',
            old_partition_id=current.serving_partition_id if current else None,
        )
    if result.status != 'flipped' or result.failed:
        _fail(f'the seed partition did not project: {result}')
    return sum(1 for m in members if m.cluster_uid is not None)


def empty_folder(folder: Path) -> None:
    """Delete what is inside ``folder`` and keep the folder: the front and the frame engine
    bind-mount these, and Docker re-creates a missing host folder as root."""
    if not folder.is_dir():
        return
    for child in folder.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


async def _seed(args: argparse.Namespace) -> int:
    from src.config import get_curation_config, get_region_fields
    from src.services.classes.registry import get_class_registry
    from src.services.curation.index_bootstrap import ensure_indexes

    cfg = get_curation_config()
    fields = get_region_fields()
    _assert_verify_scoped(cfg)

    client = make_script_opensearch([args.opensearch_url], timeout=60, max_retries=3)
    try:
        if args.wipe:
            for name in (cfg.images_index, cfg.items_index):
                try:
                    await client.indices.delete(index=name, ignore=[404])
                except OpenSearchException as exc:
                    print(f'  (wipe) {name}: {exc}')
            for sub in ('projects', 'state'):
                empty_folder(Path(args.data_root) / sub)
            jobs_dir = Path(args.data_root) / 'jobs'
            if jobs_dir.is_dir():
                for stale_job in jobs_dir.iterdir():
                    if stale_job.is_file():
                        stale_job.unlink()
            print('wiped previous harness state')

        # 1. Indexes, through the application's own bootstrap chain.
        await ensure_indexes(client)
        print(f'indexes ensured: {cfg.items_index}, {cfg.images_index}, ...')

        # 2. Class registry — before any item or label write.
        registry = get_class_registry()
        registry_ids = {}
        for name in CLASS_NAMES:
            registry_ids[name], _ = await registry.ensure_class(name, group='shipping')
        # The API adds the active region profile's class at startup; seeding
        # it here keeps a restart from changing the registry the tests read.
        await ensure_region_class()
        print(f'class registry: {len(CLASS_NAMES)} classes')

        # 3. Source images + image docs.
        image_docs = _write_images(Path(args.source_root), N_IMAGES)
        await _bulk(client, cfg.images_index, image_docs, 'image_id')
        print(f'images: {len(image_docs)} jpegs + docs -> {cfg.images_index}')

        # 4. Item docs.
        item_docs = _build_items(cfg, fields, image_docs, registry_ids)
        await _bulk(client, cfg.items_index, item_docs, 'crop_id')
        print(f'items: {len(item_docs)} docs -> {cfg.items_index}')

        # 5. Serving partition, projected onto the items.
        placed = await _serve_partition(client, item_docs)
        await client.indices.refresh(index=cfg.items_index)
        print(f'partition: {placed} items placed in {sum(c.placed for c in COHORTS)} clusters')

        count = await client.count(index=cfg.items_index)
        print(f'done. {cfg.items_index} now holds {count.get("count")} documents')
    finally:
        await client.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--opensearch-url',
        default=os.environ.get('OPENSEARCH_URL', 'http://opensearch:9200'),
        help='OpenSearch REST endpoint of the verification harness.',
    )
    parser.add_argument(
        '--data-root',
        default='/verify-data',
        help='Root of the harness data mount (its exports/state/jobs are wiped with --wipe).',
    )
    parser.add_argument(
        '--source-root',
        default=None,
        help=(
            'Where to WRITE the generated JPEGs. Defaults to the configured '
            'OP_SOURCE_ROOT. Set this when the writer (host) and the reader '
            '(container) see the mount at different paths.'
        ),
    )
    parser.add_argument(
        '--wipe',
        action='store_true',
        help='Delete the verify_* indexes, registry and job files first.',
    )
    add_project_argument(parser)
    args = parser.parse_args()
    bind_script_project(args.project)
    if args.source_root is None:
        from src.config import get_curation_config

        args.source_root = str(get_curation_config().source_root)
    return asyncio.run(run_with_engine(_seed(args), 'op-seed-live-harness'))


if __name__ == '__main__':
    raise SystemExit(main())
