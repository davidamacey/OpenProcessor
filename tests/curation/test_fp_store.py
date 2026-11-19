"""Tests for :mod:`src.services.detection.fp_store`.

The centroids are objects of the storage layer, keyed
``projects/<slug>/<RegionFields.prefix>_fp/...``; the prefix drives the key, it is not hardcoded.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from src.clients.storage.roots import RootedStore
from src.config import RegionFields
from src.config.project_context import current_project
from src.services.detection.fp_store import FalsePositiveCentroidStore, fp_store_area


if TYPE_CHECKING:
    from pathlib import Path


def _slug() -> str:
    return current_project().record.slug


class TestFpStoreArea:
    def test_default_area_follows_the_region_prefix(self) -> None:
        assert fp_store_area() == f'{RegionFields().prefix}_fp'

    def test_area_derives_from_the_injected_prefix(self) -> None:
        assert fp_store_area(RegionFields(prefix='custom')) == 'custom_fp'


class TestFalsePositiveCentroidStore:
    def test_exists_false_before_save(self, tmp_path: Path) -> None:
        rooted = RootedStore({'projects': tmp_path})
        store = FalsePositiveCentroidStore(store=rooted)
        assert store.exists() is False

    def test_load_returns_false_when_nothing_saved(self, tmp_path: Path) -> None:
        rooted = RootedStore({'projects': tmp_path})
        store = FalsePositiveCentroidStore(store=rooted)
        assert store.load() is False

    def test_load_raises_on_corrupt_metadata_instead_of_empty(self, tmp_path: Path) -> None:
        rooted = RootedStore({'projects': tmp_path})
        store = FalsePositiveCentroidStore(store=rooted)
        store.save(np.eye(2, 3, dtype=np.float32), {'subtypes': ['a']})
        (tmp_path / _slug() / 'region_fp' / 'metadata.json').write_text('{not json')
        with pytest.raises(json.JSONDecodeError):
            FalsePositiveCentroidStore(store=rooted).load()

    def test_load_tolerates_missing_metadata_file(self, tmp_path: Path) -> None:
        rooted = RootedStore({'projects': tmp_path})
        store = FalsePositiveCentroidStore(store=rooted)
        store.save(np.eye(2, 3, dtype=np.float32), {'subtypes': ['a']})
        (tmp_path / _slug() / 'region_fp' / 'metadata.json').unlink()
        reloaded = FalsePositiveCentroidStore(store=rooted)
        assert reloaded.load() is True
        assert reloaded.metadata == {}

    def test_save_then_load_round_trips_centroids_and_metadata(self, tmp_path: Path) -> None:
        rooted = RootedStore({'projects': tmp_path})
        fields = RegionFields(prefix='region')
        store = FalsePositiveCentroidStore(store=rooted, fields=fields)

        centroids = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        metadata = {'subtypes': ['glare', 'occluded']}
        store.save(centroids, metadata)

        assert store.exists() is True
        assert (tmp_path / _slug() / 'region_fp' / 'centroids.faiss').is_file()
        assert (tmp_path / _slug() / 'region_fp' / 'metadata.json').is_file()

        reloaded = FalsePositiveCentroidStore(store=rooted, fields=fields)
        assert reloaded.load() is True
        assert reloaded.metadata == metadata

    def test_search_returns_nearest_centroid_distance_and_index(self, tmp_path: Path) -> None:
        rooted = RootedStore({'projects': tmp_path})
        store = FalsePositiveCentroidStore(store=rooted)
        centroids = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        store.save(centroids, {'subtypes': ['a', 'b']})

        dist, idx = store.search(np.array([[0.9, 0.1]], dtype=np.float32))
        assert idx[0] == 0
        # Plain L2, not faiss.IndexFlatL2's raw squared L2.
        # Squared distance is (0.1)^2 + (0.1)^2 = 0.02; plain L2 is its
        # square root.
        assert dist[0] == pytest.approx(np.sqrt(0.02), abs=1e-4)

    def test_search_returns_plain_l2_not_squared_l2(self, tmp_path: Path) -> None:
        """Orthogonal unit vectors -> sqrt(2); identical -> 0.

        Every caller (auto-assign FP threshold in orchestrator.py,
        suspected-FP threshold in regions_fp.py, both documented as "L2
        on unit-norm") assumes plain L2. faiss.IndexFlatL2 returns
        *squared* L2 by design -- orthogonal unit vectors give 2.0, not
        sqrt(2) -- so the store must take the square root before
        returning.
        """
        rooted = RootedStore({'projects': tmp_path})
        store = FalsePositiveCentroidStore(store=rooted)
        orthogonal = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        store.save(orthogonal, {'subtypes': ['a', 'b']})

        # Query identical to centroid 0 -> distance 0.
        dist_identical, idx_identical = store.search(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        assert idx_identical[0] == 0
        assert dist_identical[0] == pytest.approx(0.0, abs=1e-6)

        # Query orthogonal to both centroids (nearest is a tie broken by
        # index order) -> plain L2 between orthogonal unit vectors is
        # sqrt(2), not faiss's raw squared-L2 value of 2.0.
        dist_orthogonal, _idx = store.search(np.array([[0.0, 0.0, 1.0]], dtype=np.float32))
        assert dist_orthogonal[0] == pytest.approx(np.sqrt(2.0), abs=1e-4)

    def test_two_deployments_with_different_prefixes_do_not_collide(self, tmp_path: Path) -> None:
        rooted = RootedStore({'projects': tmp_path})
        store_region = FalsePositiveCentroidStore(
            store=rooted, fields=RegionFields(prefix='region')
        )
        store_legacy = FalsePositiveCentroidStore(
            store=rooted, fields=RegionFields(prefix='legacy')
        )

        store_region.save(np.array([[1.0, 0.0]], dtype=np.float32), {'subtypes': ['region_a']})
        store_legacy.save(np.array([[0.0, 1.0]], dtype=np.float32), {'subtypes': ['legacy_a']})

        assert (tmp_path / _slug() / 'region_fp').is_dir()
        assert (tmp_path / _slug() / 'legacy_fp').is_dir()
        reloaded_region = FalsePositiveCentroidStore(
            store=rooted, fields=RegionFields(prefix='region')
        )
        reloaded_legacy = FalsePositiveCentroidStore(
            store=rooted, fields=RegionFields(prefix='legacy')
        )
        assert reloaded_region.load() is True
        assert reloaded_legacy.load() is True
        assert reloaded_region.metadata == {'subtypes': ['region_a']}
        assert reloaded_legacy.metadata == {'subtypes': ['legacy_a']}
