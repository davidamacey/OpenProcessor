"""Source items and photos as a combine's source read hands them over, for the pure page tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from src.db.repos.combine_reads import SourceItemKeys
from src.services.curation.dataset_import.mapping import MapTarget
from src.services.projects.combine.mapping import CombineMapping
from src.services.projects.combine.source import SourceItem, SourcePhoto


def crop(n: int) -> str:
    return f'{n:032x}'


def item(
    n: int,
    *,
    cls: str | None = None,
    bbox: Any = (0.1, 0.1, 0.5, 0.5),
    validated: bool = False,
    label_source: str | None = None,
    class_source: str | None = None,
    photo_key: int = 1,
    results: dict[str, list[dict[str, Any]]] | None = None,
    **state: Any,
) -> SourceItem:
    keys = SourceItemKeys(n, crop(n), photo_key, 0, 0, 0)
    fields: dict[str, Any] = {
        'item_key': n,
        'photo_key': photo_key,
        'crop_id': crop(n),
        'bbox': None if bbox is None else list(bbox),
        'class_id': None,
        'class_validated': validated,
        'label_source': label_source,
        'class_source': class_source,
        'region_validated': False,
        'region_set_complete': False,
        'geometry_revision': 0,
        'region_revision': 0,
    }
    fields.update(state)
    return SourceItem(keys, SimpleNamespace(**fields), cls, (), results or {})


def photo(n: int, *items: SourceItem, sha: bytes | None = None, **extra: Any) -> SourcePhoto:
    fields: dict[str, Any] = {
        'photo_key': n,
        'image_id': f'{n:032x}',
        'imohash': bytes([n]) * 16,
        'content_sha256': sha or bytes([n]) * 32,
        'storage_key': f'source/{n}.jpg',
        'size_bytes': 10,
        'width': 40,
        'height': 30,
        'frame': 1,
        'decode_route': 'gpu',
        'source': 'test',
        'source_identifier': None,
        'source_state': 'present',
        'client_metadata': None,
        'split': None,
        'negative': False,
        'negative_for': (),
        'items': items,
    }
    fields.update(extra)
    return SourcePhoto(**fields)


def mapping(slug: str, **targets: str | None) -> CombineMapping:
    """``class=target`` maps an item class, ``class='region:Parent'`` is not used: ``None`` skips
    the class, ``'@name'`` makes it a region class named ``name``."""
    resolved: dict[str, MapTarget] = {}
    for name, target in targets.items():
        if target is None:
            resolved[name] = MapTarget('skip')
        elif target.startswith('@'):
            resolved[name] = MapTarget('region', None, target[1:])
        else:
            resolved[name] = MapTarget('item', None, target)
    return CombineMapping(per_source={slug: resolved})
