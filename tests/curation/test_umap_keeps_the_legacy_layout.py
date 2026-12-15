"""Both CPU UMAP reducers pin the 0.5.x layout pipeline.

umap-learn 0.6 warns that the default of ``compatibility_layout`` will switch to the new
recursive-initialisation / Adam pipeline, which gives different embeddings. A persisted reducer
(``umap_state``) and the map a user already saw must not change under an upgrade, so the choice
is explicit: the legacy pipeline, until a re-fit is planned on purpose.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from src.services.curation import embedding_viz
from src.services.curation.clustering import embedding_reduce


def _builders() -> list[tuple[str, object]]:
    return [
        ('cluster_reducer', lambda: embedding_reduce._build_cpu_reducer(200)),
        ('viz_reducer', embedding_viz._build_reducer),
    ]


@pytest.mark.parametrize(('name', 'build'), _builders(), ids=[n for n, _ in _builders()])
def test_the_reducer_chooses_its_layout_pipeline_and_fits_without_the_default_warning(
    name: str, build: Callable[[], Any]
) -> None:
    reducer = build()
    assert reducer.compatibility_layout is True, name
    x = np.random.RandomState(0).randn(200, 16).astype('float32')
    with warnings.catch_warnings():
        warnings.simplefilter('error', FutureWarning)
        warnings.filterwarnings('ignore', message='n_jobs value')
        reducer.fit(x)
