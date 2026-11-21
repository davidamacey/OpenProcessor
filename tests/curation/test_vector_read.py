"""The superseded vector readers stay gone."""

from __future__ import annotations

from src.services.curation.clustering import pool_snapshot, region_box_rows, residual_fetch


def test_the_superseded_readers_are_gone() -> None:
    assert not hasattr(residual_fetch, 'fetch_residual_embeddings_parallel')
    assert not hasattr(residual_fetch, '_fetch_one_slice')
    assert not hasattr(pool_snapshot, 'PAGE')
    assert not hasattr(region_box_rows, '_SCROLL_PAGE')
