"""``GET /viz/projection`` under the shared item filter: the points the filter leaves out are
served dimmed (``matched: false``) rather than dropped, and the legend of classes and colour slots is
served. Which rows the filter matches and the box on the scatter are proved on PostgreSQL by
``tests/db/test_score_pages.py``."""

from __future__ import annotations

import pytest
from config_store.memory_settings import current

from curation import viz_read_fakes
from src.domain.item_filter import ItemFilter
from src.services.curation import embedding_viz_read
from tests._fake_args import fake_session


PROJECT = viz_read_fakes.PROJECT


@pytest.fixture(autouse=True)
def _projection_state() -> None:
    current().projection = {'projection_version': 'umap_viz_v1', 'fitted_at': 't0', 'n_points': 4}


async def _served(monkeypatch: pytest.MonkeyPatch, *points) -> dict:
    viz_read_fakes.Reads(monkeypatch, list(points), items=4)
    return await embedding_viz_read.get_cached_projection(
        fake_session(object()), PROJECT, ItemFilter()
    )


@pytest.mark.asyncio
async def test_unmatched_points_are_served_dimmed_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    got = await _served(
        monkeypatch,
        viz_read_fakes.point('a', class_name='sedan'),
        viz_read_fakes.point('c', class_name='truck', matched=False),
    )
    assert {p['crop_id']: p['matched'] for p in got['points']} == {'a': True, 'c': False}


@pytest.mark.asyncio
async def test_every_point_serves_its_thumbnail_with_the_content_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embedding_viz_read, 'project_api_base', lambda: '/p')
    got = await _served(
        monkeypatch, viz_read_fakes.point('a', cache_key='bbbbbbbbbbbb', revision=-5)
    )
    [served] = got['points']
    assert served['thumbnail_url'] == '/p/crops/a/thumbnail?v=-5&c=bbbbbbbbbbbb'
    assert 'cache_key' not in served
    assert 'revision' not in served


@pytest.mark.asyncio
async def test_legend_is_served(monkeypatch: pytest.MonkeyPatch) -> None:
    got = await _served(
        monkeypatch,
        viz_read_fakes.point('a', class_name='sedan'),
        viz_read_fakes.point('b', class_name='sedan'),
        viz_read_fakes.point('c', class_name='truck'),
        viz_read_fakes.point('d', class_name=None),
    )
    assert got['legend'] == [
        {'class_name': 'sedan', 'colour_index': 0, 'count': 2},
        {'class_name': 'truck', 'colour_index': 1, 'count': 1},
        {'class_name': None, 'colour_index': 2, 'count': 1},
    ]
    by_id = {p['crop_id']: p['colour_index'] for p in got['points']}
    assert by_id == {'a': 0, 'b': 0, 'c': 1, 'd': 2}


def test_an_inverted_viz_box_is_refused() -> None:
    with pytest.raises(ValueError, match='viz_box'):
        ItemFilter(viz_box=(2.0, 0.0, 1.0, 1.0))
