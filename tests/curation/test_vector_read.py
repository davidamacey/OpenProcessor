"""The superseded vector readers stay gone."""

from __future__ import annotations

from importlib.util import find_spec

from src.services.curation.clustering import pool_snapshot, residual_fetch


def test_the_superseded_readers_are_gone() -> None:
    assert not hasattr(residual_fetch, 'fetch_residual_embeddings_parallel')
    assert not hasattr(residual_fetch, '_fetch_one_slice')
    assert not hasattr(pool_snapshot, 'PAGE')
    assert find_spec('src.services.curation.clustering.region_box_rows') is None
