"""What the live tests read from the record: the seeded cohorts, an item's served view and its history.

The record (PostgreSQL) is the only store of items, boxes, classes and placements. A test asks the
public routes first (what a user sees); the few facts no route serves (the serving partition's
placement of an item, a project's row counts) are read with ``psql`` through ``_compose.psql``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

from scripts.curation.seed_live_harness import COHORTS, seed_crop_id

from ._compose import psql
from .conftest import PROJECT_SLUG, VERIFY_DATA_DIR


if TYPE_CHECKING:
    from pathlib import Path


_COHORT_SIZES = {cohort.prefix: cohort.size for cohort in COHORTS}


def cohort_crop_ids(prefix: str, limit: int = 50) -> list[str]:
    """Wire ids of the first ``limit`` members of a seeded cohort, in member order (the seed names
    each object by its cohort and member number: ``seed_live_harness.seed_crop_id``)."""
    return [seed_crop_id(prefix, i) for i in range(min(limit, _COHORT_SIZES[prefix]))]


def item_doc(api_client: Any, crop_id: str) -> dict[str, Any]:
    """The item as ``GET /crops/{crop_id}`` serves it."""
    resp = api_client.get(f'/crops/{crop_id}')
    assert resp.status_code == 200, resp.text
    body: dict[str, Any] = resp.json()
    return body


def history(api_client: Any, crop_id: str) -> list[dict[str, Any]]:
    """The item's class decisions, oldest first (``GET /crops/{crop_id}/history``)."""
    resp = api_client.get(f'/crops/{crop_id}/history')
    assert resp.status_code == 200, resp.text
    entries: list[dict[str, Any]] = resp.json()['entries']
    return entries


def placement(crop_id: str, slug: str = PROJECT_SLUG) -> dict[str, Any]:
    """The serving item partition's placement of an item: ``partition_id``, ``cluster_uid``,
    ``score``, ``margin`` (``{}`` when the item has none). The item's own ``cluster``
    field is not served by ``GET /crops/{id}``, so the membership row is the witness."""
    slug = slug.replace("'", "''")
    out = psql(
        'SELECT row_to_json(x) FROM (SELECT m.partition_id, m.cluster_uid, m.score, m.margin '  # nosec B608
        'FROM cluster_memberships m JOIN cluster_activations a '
        "ON a.serving_partition_id = m.partition_id AND a.target = 'item' "
        f"WHERE a.project_id = (SELECT id FROM projects WHERE slug = '{slug}') "
        'AND m.subject_key = (SELECT item_key FROM items WHERE project_id = a.project_id '
        f"AND crop_id = '{crop_id}'::uuid) LIMIT 1) x"
    )
    return dict(json.loads(out)) if out else {}


def served_url(url: str) -> tuple[str, dict[str, str]]:
    """A picture URL the wire serves as its path and its query, one value per name. A crop, region or
    photo picture URL carries the cache key of the photo's content as ``c`` (fc32578b59) and a crop's
    the digest of its box as ``v``."""
    parts = urlsplit(url)
    query = {
        name: values[-1] for name, values in parse_qs(parts.query, strict_parsing=True).items()
    }
    return parts.path, query


def crop_files(image_id: str, slug: str = PROJECT_SLUG) -> set[str]:
    """The crop files a folder store holds for one photo: the names under
    ``<store>/projects/<key>/derived/crops/<image id>/`` (``storage_keys`` names a crop by its box)."""
    slug = slug.replace("'", "''")
    key = int(psql(f"SELECT lock_key FROM projects WHERE slug = '{slug}'"))  # nosec B608
    folder = VERIFY_DATA_DIR / 'store' / 'projects' / str(key) / 'derived' / 'crops' / image_id
    return {p.name for p in folder.iterdir()} if folder.is_dir() else set()


def exports_dir(slug: str = PROJECT_SLUG) -> Path:
    """The host side of a project's exports folder: ``<store>/projects/<key>/derived/exports``, the
    key being ``projects.lock_key`` (no route serves it)."""
    slug = slug.replace("'", "''")
    key = int(psql(f"SELECT lock_key FROM projects WHERE slug = '{slug}'"))  # nosec B608
    return VERIFY_DATA_DIR / 'store' / 'projects' / str(key) / 'derived' / 'exports'


def cohort_cluster_uid(prefix: str) -> str:
    """The serving-partition cluster the seed placed the first object of a cohort in."""
    uid = placement(seed_crop_id(prefix, 0)).get('cluster_uid')
    assert uid, f'cohort {prefix} has no cluster: the seed partition was not served'
    return str(uid)


def box_placements(crop_id: str, slug: str = PROJECT_SLUG) -> list[str]:
    """The serving region-box partition's cluster of each box of an item, by box id (the box
    wire carries no cluster, so the membership rows are the witness); ``[]`` when none serves."""
    slug = slug.replace("'", "''")
    out = psql(
        "SELECT coalesce(json_agg(m.cluster_uid ORDER BY b.box_id), '[]') "  # nosec B608
        'FROM box_state b JOIN cluster_memberships m ON m.subject_key = b.box_key '
        'JOIN cluster_activations a ON a.serving_partition_id = m.partition_id '
        "AND a.target = 'region_box' "
        f"WHERE a.project_id = (SELECT id FROM projects WHERE slug = '{slug}') "
        'AND b.item_key = (SELECT item_key FROM items WHERE project_id = a.project_id '
        f"AND crop_id = '{crop_id}'::uuid)"
    )
    return [str(uid) for uid in json.loads(out)]


def newest_claim_payload(crop_id: str, kind: str, slug: str = PROJECT_SLUG) -> dict[str, Any]:
    """The payload of the newest claim of ``kind`` on an item (``{}`` when it has none); for what
    a claim carries and no route serves, such as the note of a ``needs_new_class`` flag."""
    slug = slug.replace("'", "''")
    out = psql(
        'SELECT payload FROM claims '  # nosec B608
        f"WHERE project_id = (SELECT id FROM projects WHERE slug = '{slug}') "
        f"AND subject_crop_id = '{crop_id}'::uuid AND kind = '{kind}' "
        'ORDER BY claim_id DESC LIMIT 1'
    )
    return dict(json.loads(out)) if out else {}


def newest_vlm_raw_label(crop_id: str, slug: str = PROJECT_SLUG) -> str | None:
    """The answer text of the newest VLM class opinion of an item, as the model gave it (the item
    wire serves ``vlm_raw_class`` only for a name outside the registry); ``None`` without one."""
    slug = slug.replace("'", "''")
    out = psql(
        'SELECT o.raw_label FROM class_opinions o '  # nosec B608
        f"WHERE o.project_id = (SELECT id FROM projects WHERE slug = '{slug}') "
        "AND o.source = 'vlm' AND o.item_key = (SELECT item_key FROM items "
        f"WHERE project_id = o.project_id AND crop_id = '{crop_id}'::uuid) "
        'ORDER BY o.created_at DESC LIMIT 1'
    )
    return out or None


def placements(slug: str) -> dict[str, dict[str, Any]]:
    """The serving item partition's placement of every placed item of a project, by wire crop id
    (``partition_id``, ``cluster_uid``)."""
    slug = slug.replace("'", "''")
    out = psql(
        "SELECT coalesce(json_object_agg(replace(i.crop_id::text, '-', ''), "  # nosec B608
        "json_build_object('partition_id', m.partition_id, 'cluster_uid', m.cluster_uid)), '{}') "
        'FROM cluster_memberships m JOIN cluster_activations a '
        "ON a.serving_partition_id = m.partition_id AND a.target = 'item' "
        'JOIN items i ON i.item_key = m.subject_key AND i.project_id = a.project_id '
        f"WHERE a.project_id = (SELECT id FROM projects WHERE slug = '{slug}')"
    )
    return dict(json.loads(out))
