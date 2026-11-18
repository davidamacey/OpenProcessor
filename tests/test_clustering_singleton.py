"""Coverage for the ``ClusteringService`` singleton bootstrap and its
``load_index`` fail-open branch.

This module is pure collateral test-drop damage — it predates the
curation port and has zero import dependency on it — so this is a
straight restoration, not a genericization port.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

import src.services.visual_search.clustering as clustering_mod
from src.config.cluster_index import ClusterIndex
from src.services.visual_search.clustering import ClusteringService, get_clustering_service


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def _reset_singleton() -> Iterator[None]:
    """The module-level singleton survives across tests in the same
    session; clear it before and after so each test exercises a clean
    first-creation branch."""
    clustering_mod._clustering_service = None
    yield
    clustering_mod._clustering_service = None


def test_get_clustering_service_constructs_with_given_args(tmp_path: Path) -> None:
    svc = get_clustering_service(index_dir=tmp_path, use_gpu=False)
    assert isinstance(svc, ClusteringService)
    assert svc.index_dir == tmp_path
    assert svc.use_gpu is False


def test_get_clustering_service_is_a_singleton(tmp_path: Path) -> None:
    """Subsequent calls return the SAME instance and ignore new args —
    a literal expectation, not a re-derived one: a second call with a
    different index_dir must NOT rebuild the service."""
    a = get_clustering_service(index_dir=tmp_path, use_gpu=False)
    b = get_clustering_service(index_dir=tmp_path / 'other', use_gpu=True)
    assert a is b
    assert b.index_dir == tmp_path  # unchanged — the first call won


def test_load_index_returns_false_when_no_file_on_disk(tmp_path: Path) -> None:
    svc = ClusteringService(index_dir=tmp_path, use_gpu=False)
    assert svc.load_index(ClusterIndex.GLOBAL) is False
    assert ClusterIndex.GLOBAL not in svc._indexes


def test_load_index_fail_open_swallows_a_corrupt_index_file(tmp_path: Path) -> None:
    """The fail-open branch: a present-but-unreadable index file must
    not raise — ``load_index`` logs and returns False so a corrupt
    on-disk index degrades to "untrained", not a service outage."""
    index_path = tmp_path / f'{ClusterIndex.GLOBAL.value}.index'
    index_path.write_bytes(b'not a real faiss index')

    svc = ClusteringService(index_dir=tmp_path, use_gpu=False)
    assert svc.load_index(ClusterIndex.GLOBAL) is False
    assert ClusterIndex.GLOBAL not in svc._indexes


def test_load_index_success_populates_indexes_and_metadata(tmp_path: Path) -> None:
    """Non-regression: a real index file still loads successfully and
    populates both ``_indexes`` and ``_training_metadata`` when present."""
    svc = ClusteringService(index_dir=tmp_path, use_gpu=False, widths={ClusterIndex.GLOBAL: 8})
    faiss = pytest.importorskip('faiss')
    quantizer = faiss.IndexFlatL2(8)
    index = faiss.IndexIVFFlat(quantizer, 8, 4)
    import numpy as np

    training = np.random.default_rng(0).random((64, 8), dtype='float32')
    index.train(training)

    index_path = tmp_path / f'{ClusterIndex.GLOBAL.value}.index'
    faiss.write_index(index, str(index_path))
    meta_path = tmp_path / f'{ClusterIndex.GLOBAL.value}.meta.json'
    meta_path.write_text(json.dumps({'trained_at': '2026-01-01T00:00:00'}))

    assert svc.load_index(ClusterIndex.GLOBAL) is True
    assert ClusterIndex.GLOBAL in svc._indexes
    assert svc._training_metadata[ClusterIndex.GLOBAL]['trained_at'] == '2026-01-01T00:00:00'


def _trained_service(tmp_path: Path) -> tuple[ClusteringService, Any]:
    import asyncio

    import numpy as np

    pytest.importorskip('faiss')
    svc = ClusteringService(index_dir=tmp_path, use_gpu=False, widths={ClusterIndex.GLOBAL: 8})
    vectors = np.random.default_rng(1).random((200, 8), dtype='float32')
    asyncio.run(svc.train_index(ClusterIndex.GLOBAL, vectors, n_clusters=4))
    return svc, vectors


def test_trained_index_survives_a_restart(tmp_path: Path) -> None:
    svc, vectors = _trained_service(tmp_path)
    restarted = ClusteringService(
        index_dir=tmp_path, use_gpu=False, widths={ClusterIndex.GLOBAL: 8}
    )

    assert restarted.is_trained(ClusterIndex.GLOBAL)
    for vec in vectors[:10]:
        before = svc.assign_cluster(ClusterIndex.GLOBAL, vec)
        after = restarted.assign_cluster(ClusterIndex.GLOBAL, vec)
        assert (after.cluster_id, after.distance) == (before.cluster_id, before.distance)
    assert not list(tmp_path.glob('*.tmp*'))


def test_corrupt_persisted_index_is_untrained_not_a_crash(tmp_path: Path) -> None:
    (tmp_path / f'{ClusterIndex.GLOBAL.value}.index').write_bytes(b'garbage')
    svc = ClusteringService(index_dir=tmp_path, use_gpu=False, widths={ClusterIndex.GLOBAL: 8})
    assert svc.is_trained(ClusterIndex.GLOBAL) is False
    assert svc.is_trained(ClusterIndex.GLOBAL) is False


def test_dimension_mismatched_persisted_index_is_rejected(tmp_path: Path) -> None:
    _trained_service(tmp_path)
    wrong = ClusteringService(index_dir=tmp_path, use_gpu=False, widths={ClusterIndex.GLOBAL: 16})
    assert wrong.is_trained(ClusterIndex.GLOBAL) is False
    assert ClusterIndex.GLOBAL not in wrong._indexes


def test_saved_metadata_is_plain_json_and_a_pickled_file_is_not_loaded(tmp_path: Path) -> None:
    """Metadata persists as JSON (arrays plus parameters); a pickled array in the
    old location is neither read nor executed."""
    _trained_service(tmp_path)
    meta = json.loads((tmp_path / f'{ClusterIndex.GLOBAL.value}.meta.json').read_text())
    assert meta['n_clusters'] == 4

    (tmp_path / f'{ClusterIndex.GLOBAL.value}.meta.json').write_bytes(b'\x80\x04not json')
    restarted = ClusteringService(
        index_dir=tmp_path, use_gpu=False, widths={ClusterIndex.GLOBAL: 8}
    )
    assert restarted.is_trained(ClusterIndex.GLOBAL) is False


def test_load_index_does_not_swallow_a_bug(tmp_path: Path) -> None:
    """Only what faiss, the file and the JSON metadata raise means "unloadable"; a TypeError
    from our own code must surface."""
    (tmp_path / f'{ClusterIndex.GLOBAL.value}.index').write_bytes(b'x')
    svc = ClusteringService(index_dir=tmp_path, use_gpu=False)

    class _Faiss:
        @staticmethod
        def read_index(_path: str) -> None:
            raise TypeError('bug')

    svc._faiss = _Faiss()  # type: ignore[assignment]
    with pytest.raises(TypeError):
        svc.load_index(ClusterIndex.GLOBAL)


def test_each_index_trains_and_reloads_at_its_own_width(tmp_path: Path) -> None:
    """The face index holds ArcFace vectors (``FACE_DIM`` wide) beside the core encoder's:
    one service trains, saves and reloads both, and refuses the other index's width."""
    import asyncio

    import numpy as np

    from src.clients.opensearch.indexes import FACE_DIM
    from src.services.core_encoder import core_encoder

    pytest.importorskip('faiss')
    rng = np.random.default_rng(2)
    frame_width = core_encoder().frame.width
    assert frame_width != FACE_DIM, 'this test needs a core encoder that is not 512 wide'
    faces = rng.random((200, FACE_DIM), dtype='float32')
    frames = rng.random((200, frame_width), dtype='float32')
    svc = ClusteringService(index_dir=tmp_path, use_gpu=False)

    asyncio.run(svc.train_index(ClusterIndex.FACES, faces, n_clusters=4))
    asyncio.run(svc.train_index(ClusterIndex.GLOBAL, frames, n_clusters=4))
    with pytest.raises(ValueError, match='Expected shape'):
        asyncio.run(svc.train_index(ClusterIndex.FACES, frames, n_clusters=4))

    restarted = ClusteringService(index_dir=tmp_path, use_gpu=False)
    assert restarted.is_trained(ClusterIndex.FACES)
    assert restarted.is_trained(ClusterIndex.GLOBAL)
    assert restarted.assign_cluster(ClusterIndex.FACES, faces[0]).cluster_id >= 0
