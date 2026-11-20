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
3. ~490 objects stored as the record (the path ingest takes): a photo row per
   image, an item per object through attach with its detection, probe
   prediction, machine class opinion and region result rows, the people's
   decisions (a settled label, an exclusion) as claims, and the item, box and
   frame vectors. One serving-partition cluster per cohort, plus unassigned
   noise and excluded items. An object's wire id is :func:`seed_crop_id`.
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
   real to read; its photo row keys it as a file of the source folder.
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
import math
import os
import shutil
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from opensearchpy.exceptions import OpenSearchException
from sqlalchemy import func, select


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clients.photo_path import file_key
from src.config.project_context import current_project_key
from src.config.region_state import RegionStatus
from src.db.engine import run_with_engine
from src.db.models.items import Item
from src.db.repos.analysers import get_or_create_analyser, renditions_analyser
from src.db.repos.embedding_spaces import list_spaces
from src.db.repos.photos import (
    NewPhoto,
    insert_photos,
    lock_imohashes,
    lock_original_hashes,
    photo_keys_by_image_id,
)
from src.db.repos.results import ResultWrite
from src.db.repos.vectors import VectorRow, box_keys_of_items, insert_vectors, missing_vector_tables
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders import ItemView, exclude, label
from src.domain.content_ref import ContentRef
from src.domain.decode_route import GPU
from src.domain.embedding_spaces import Role, Target
from src.services.config_store.bound_project import bound_project_id
from src.services.curation.region_class import ensure_region_class
from src.services.projects.guard import make_script_opensearch
from src.services.projects.script_binding import add_project_argument, bind_script_project
from src.services.record.apply import apply
from src.services.record.attach import FoundObject, attach
from src.services.record.context import fold_context


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft
    from src.services.record.attach import AttachOutcome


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
IMAGE_SIDE = 96
SEED_SOURCE = 'verify_src'
DETECTOR_NAME = 'fake_detector'
_CROP_ID_NAMESPACE = uuid.UUID('6f1c3b5e-0d54-4a53-9a43-7a0b6c1f2d10')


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


def seed_crop_id(prefix: str, member_index: int) -> str:
    """The wire id of a seeded object: a fixed function of its cohort prefix and member number, so
    a test addresses a cohort member without a lookup and a re-seed names the same objects."""
    return uuid.uuid5(_CROP_ID_NAMESPACE, f'{prefix}_{member_index:04d}').hex


def _write_images(source_root: Path, count: int) -> list[dict[str, Any]]:
    """Write ``count`` tiny solid-colour JPEGs; return one entry per photo with its content."""
    from PIL import Image

    source_root.mkdir(parents=True, exist_ok=True)
    docs: list[dict[str, Any]] = []
    for i in range(count):
        path = source_root / f'img_{i:03d}.jpg'
        colour = (37 * i % 256, 91 * i % 256, 151 * i % 256)
        Image.new('RGB', (IMAGE_SIDE, IMAGE_SIDE), colour).save(path, format='JPEG', quality=80)
        docs.append(
            {
                'image_id': f'{i:032x}',
                'image_path': str(path),
                'content': ContentRef.of_bytes(path.read_bytes()),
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


def _region_fields(region: str, *, global_index: int, vector: Any) -> dict[str, Any]:
    """The region side of a seeded item: one to three boxes, each with its own vector (a
    false-positive cohort item holds one false_positive box)."""
    import numpy as np

    is_fp = region == RegionStatus.FALSE_POSITIVE
    n_boxes = 1 if is_fp else 1 + (global_index % 3)
    boxes = [
        {
            'box_id': f'b{k + 1}',
            'bbox': _region_bbox_for(global_index + k * 5),
            'state': RegionStatus.FALSE_POSITIVE.value if is_fp else 'accepted',
            'score': round(0.35 + ((global_index + k) % 60) / 100.0, 3),
            'vector': _round_vec(np.roll(vector, k) if k else vector),
        }
        for k in range(n_boxes)
    ]
    return {
        'boxes': boxes,
        'region_status': (RegionStatus.FALSE_POSITIVE if is_fp else RegionStatus.DETECTED).value,
        'region_verified': not is_fp,
    }


def _build_items(
    item_dim: int, image_docs: list[dict[str, Any]], registry_ids: dict[str, int]
) -> list[dict[str, Any]]:
    """Materialize every seeded item, deterministically.

    A cohort names its class by slot in ``CLASS_NAMES``; ``class_id`` is the id the registry gave
    that name (the region class is seeded first, so the slot is not the id).
    """
    import numpy as np

    rng = np.random.default_rng(RANDOM_SEED)
    docs: list[dict[str, Any]] = []
    global_index = 0

    for cohort in COHORTS:
        centroids = _unit_vectors(rng, cohort.subgroups, item_dim)
        region_centroids = _unit_vectors(rng, max(cohort.subgroups, 1), item_dim)
        per_group = [cohort.size // cohort.subgroups] * cohort.subgroups
        for i in range(cohort.size - sum(per_group)):
            per_group[i] += 1

        member_index = 0
        for group_idx, group_size in enumerate(per_group):
            vectors = _members_around(rng, centroids[group_idx], group_size, item_dim)
            region_vectors = _members_around(rng, region_centroids[group_idx], group_size, item_dim)
            for local_idx in range(group_size):
                image = image_docs[global_index % len(image_docs)]
                is_minority = (
                    cohort.minority_class_id is not None and member_index < cohort.minority_count
                )
                class_id = cohort.minority_class_id if is_minority else cohort.class_id
                class_name = CLASS_NAMES[class_id] if class_id is not None else None
                class_id = registry_ids[class_name] if class_name is not None else None
                # Half of the pure class cluster is a settled human label.
                class_source = cohort.class_source
                if cohort.prefix == 'cls0' and member_index % 5 < 2:
                    class_source = 'human'

                doc: dict[str, Any] = {
                    'crop_id': seed_crop_id(cohort.prefix, member_index),
                    'cohort': cohort.prefix,
                    'image_id': image['image_id'],
                    'bbox': _bbox_for(global_index),
                    'class_id': class_id,
                    'class_name': class_name,
                    'class_source': class_source,
                    'excluded': cohort.excluded,
                    'confidence': round(0.45 + (global_index % 50) / 100.0, 3),
                    'blur_lap_var': round(20.0 + (global_index % 40), 3),
                    'blur_lap_ratio': round(0.3 + (global_index % 60) / 100.0, 3),
                    # Stored probe predictions so the review-queue sorting and
                    # the mistakenness scorer need no model at all.
                    'probe_class': class_name or CLASS_NAMES[global_index % 8],
                    'probe_entropy': round(0.05 + (global_index % 90) / 100.0, 4),
                    'probe_confidence': round(0.99 - (global_index % 90) / 100.0, 4),
                    'probe_margin': round(0.02 + (global_index % 50) / 100.0, 4),
                    'vector': _round_vec(vectors[local_idx]),
                }
                if cohort.region:
                    doc.update(
                        _region_fields(
                            cohort.region,
                            global_index=global_index,
                            vector=region_vectors[local_idx],
                        )
                    )
                docs.append(doc)
                member_index += 1
                global_index += 1
    return docs


@dataclass(frozen=True)
class _Analysers:
    detector: int
    classifier: int
    probe: int
    region: int
    renditions: int


async def _seed_analysers(session: AsyncSession) -> _Analysers:
    async def make(kind: str, name: str) -> int:
        return await get_or_create_analyser(
            session, kind=kind, name=name, version='1', params={'seed': 'live_harness'}
        )

    return _Analysers(
        detector=await make('detector', DETECTOR_NAME),
        classifier=await make('classifier', 'seed_classifier'),
        probe=await make('probe', 'seed_probe'),
        region=await make('region_stage', 'seed_region_stage'),
        renditions=await renditions_analyser(session),
    )


def _found_object(doc: dict[str, Any], a: _Analysers, registry_ids: dict[str, int]) -> FoundObject:
    """The object as an engine run would have found it, with the machine results of its item."""
    detection = {
        'analyser_id': a.detector,
        'bbox': doc['bbox'],
        'class_name': None,
        'class_id': None,
        'confidence': doc['confidence'],
        'proposal_name': None,
        'blur_lap_var': doc['blur_lap_var'],
        'blur_lap_ratio': doc['blur_lap_ratio'],
        'blur_full_var': 100.0,
        'prompt': None,
        'mask_polygon': None,
    }
    results: dict[str, list[dict[str, Any]]] = {
        'probe_predictions': [
            {
                'analyser_id': a.probe,
                'class_name': doc['probe_class'],
                'class_id_hint': registry_ids.get(doc['probe_class']),
                'entropy': doc['probe_entropy'],
                'confidence': doc['probe_confidence'],
                'margin': doc['probe_margin'],
            }
        ]
    }
    if doc['class_source'] == 'secondary_model':
        results['class_opinions'] = [
            {
                'source': 'classifier',
                'analyser_id': a.classifier,
                'class_name': doc['class_name'],
                'class_id_hint': doc['class_id'],
                'outcome': 'matched',
                'confidence': doc['confidence'],
            }
        ]
    if 'boxes' in doc:
        results['item_region_results'] = [
            {
                'analyser_id': a.region,
                'status': doc['region_status'],
                'verified': doc['region_verified'],
                'detector_chain': [f'{DETECTOR_NAME}:hit'],
            }
        ]
        results['region_boxes'] = [
            {
                'box_id': b['box_id'],
                'analyser_id': a.region,
                'region_seq': 1,
                'bbox': b['bbox'],
                'state': b['state'],
                'score': b['score'],
                'detector': DETECTOR_NAME,
                'detector_version': '1',
                'source': 'detector',
            }
            for b in doc['boxes']
        ]
    x1, y1, x2, y2 = doc['bbox']
    return FoundObject(doc['crop_id'], (x1, y1, x2, y2), detection, results)


def _person_claims(docs: list[dict[str, Any]], photos: dict[str, int]) -> list[ClaimDraft]:
    """The human decisions of the seed as claims: a settled label, an exclusion."""
    drafts: list[ClaimDraft] = []
    for doc in docs:
        if doc['class_source'] != 'human' and not doc['excluded']:
            continue
        x1, y1, x2, y2 = doc['bbox']
        view = ItemView(
            doc['crop_id'], photos[doc['image_id']], 1, (x1, y1, x2, y2), (x1, y1, x2, y2)
        )
        if doc['excluded']:
            drafts += exclude(view, reason='ignore', op_id=_op_id('exclude'))
        else:
            drafts += label(
                view,
                class_name=doc['class_name'],
                class_id_hint=doc['class_id'],
                op_id=_op_id(f'label_{doc["cohort"]}'),
            )
    return drafts


def _op_id(name: str) -> str:
    """One operation id per kind of decision, fixed: a re-seed replays the same operations, which
    append nothing twice."""
    return str(uuid.uuid5(_CROP_ID_NAMESPACE, f'seed_op_{name}'))


async def _store_photos(
    session: AsyncSession, project: uuid.UUID, lock_key: int, image_docs: list[dict[str, Any]]
) -> tuple[dict[str, int], set[int]]:
    """The photos' keys by wire id and the keys stored now, locked and inserted in ingest's order."""
    keys = await photo_keys_by_image_id(session, project, [d['image_id'] for d in image_docs])
    new = [d for d in image_docs if d['image_id'] not in keys]
    await lock_imohashes(session, project, sorted(d['content'].imohash for d in new))
    await lock_original_hashes(session, lock_key, [d['content'].sha256 for d in new])
    stored = await insert_photos(
        session,
        project,
        [
            NewPhoto(
                image_id=d['image_id'],
                imohash=bytes.fromhex(d['content'].imohash),
                content_sha256=bytes.fromhex(d['content'].sha256),
                storage_key=file_key(d['image_path']),
                size_bytes=d['content'].size,
                width=IMAGE_SIDE,
                height=IMAGE_SIDE,
                frame=1,
                decode_route=GPU,
                source=SEED_SOURCE,
            )
            for d in new
        ],
    )
    return {**keys, **stored}, set(stored.values())


async def _write_vectors(
    session: AsyncSession,
    project: uuid.UUID,
    lock_key: int,
    docs: list[dict[str, Any]],
    attached: AttachOutcome,
    new_photos: dict[str, int],
) -> None:
    """The vectors of the items created now, of their boxes and of the new photos."""
    import numpy as np

    live = await list_spaces(session, project, live_only=True)
    primary = {s.target: s for s in live if s.role is Role.PRIMARY}
    missing = await missing_vector_tables(session, lock_key, list(primary.values()))
    if missing:
        _fail(f'the project has no vector tables for the spaces {missing}: create a new project')
    created = set(attached.created)
    made = [d for d in docs if attached.item_keys[d['crop_id']] in created]
    await insert_vectors(
        session,
        project,
        lock_key,
        primary[Target.ITEM],
        [VectorRow(attached.item_keys[d['crop_id']], d['vector']) for d in made],
    )
    box_keys = await box_keys_of_items(session, [attached.item_keys[d['crop_id']] for d in made])
    await insert_vectors(
        session,
        project,
        lock_key,
        primary[Target.BOX],
        [
            VectorRow(box_keys[(attached.item_keys[d['crop_id']], b['box_id'])], b['vector'])
            for d in made
            for b in d.get('boxes', ())
        ],
    )
    frame_rng = np.random.default_rng(RANDOM_SEED + 1)
    frames = _unit_vectors(frame_rng, N_IMAGES, primary[Target.FRAME].dim)
    await insert_vectors(
        session,
        project,
        lock_key,
        primary[Target.FRAME],
        [
            VectorRow(key, _round_vec(frames[int(image_id, 16) % N_IMAGES]))
            for image_id, key in new_photos.items()
        ],
    )


async def _write_record(
    image_docs: list[dict[str, Any]], docs: list[dict[str, Any]], registry_ids: dict[str, int]
) -> int:
    """Store the seed as the record: photos, objects through attach, the machine results, the
    people's decisions as claims, then the vectors, in one transaction (the order ingest uses).
    Returns the number of items stored now."""
    project = await bound_project_id()
    lock_key = current_project_key()
    async with async_session_factory()() as session, project_tx(session, project):
        context = await fold_context(session, project)
        analysers = await _seed_analysers(session)
        photos, new_keys = await _store_photos(session, project, lock_key, image_docs)
        found: dict[int, list[FoundObject]] = {key: [] for key in photos.values()}
        for doc in docs:
            found[photos[doc['image_id']]].append(_found_object(doc, analysers, registry_ids))
        derivatives = [
            {
                'photo_key': key,
                'analyser_id': analysers.renditions,
                'thumbhash': None,
                'aspect': 1.0,
                'grid_key': None,
            }
            for key in sorted(photos.values())
        ]
        attached = await attach(
            session,
            project,
            sorted(found),
            found,
            context,
            lock_key=lock_key,
            results=[ResultWrite('photo_derivatives', derivatives)],
        )
        claims = _person_claims(docs, photos)
        if claims:
            await apply(
                session,
                project,
                claims=claims,
                item_keys=sorted(attached.item_keys.values()),
                context=context,
            )
        await _write_vectors(
            session,
            project,
            lock_key,
            docs,
            attached,
            {i: k for i, k in photos.items() if k in new_keys},
        )
    return len(attached.created)


async def _items_in_record() -> int:
    """How many items the bound project's record holds (what the harness fixture counts too)."""
    project = await bound_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return int(
            await session.scalar(
                select(func.count()).select_from(Item).where(Item.project_id == project)
            )
            or 0
        )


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
            cohort = by_prefix[doc['cohort']]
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
    from src.config import get_curation_config
    from src.services.classes.registry import get_class_registry
    from src.services.curation.index_bootstrap import ensure_indexes

    cfg = get_curation_config()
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
        print(f'images: {len(image_docs)} jpegs')

        # 4. Item docs.
        item_docs = _build_items(cfg.encoder_embedding_dim, image_docs, registry_ids)
        stored = await _write_record(image_docs, item_docs, registry_ids)
        print(f'items: {len(item_docs)} objects, {stored} stored now, in the record')

        # 5. Serving partition, projected onto the items.
        placed = await _serve_partition(client, item_docs)
        await client.indices.refresh(index=cfg.items_index)
        print(f'partition: {placed} items placed in {sum(c.placed for c in COHORTS)} clusters')

        print(f'done. the record now holds {await _items_in_record()} items')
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
