"""Saved searches on a real PostgreSQL (database tier, pending the wave run), for a PE library and a MobileCLIP
library.

A library takes the install's encoder at creation (``OP_CORE_ENCODER``), so each test builds its library under
the encoder it names and the frame space of that library (a different vector width and model) holds the
photos' made-up vectors: photo ``n`` is a unit vector leaning ``TILT_STEP`` less to axis 0 than photo
``n - 1``, so the cosine of the word "beach" (a unit vector on axis 0, from a fake text tower) ranks them in
order of ``n`` and every one passes the model's search floor. What is proved: reopening a saved search
gives the same first 50 photos as the search it kept, on either encoder; the album list shows it with no
count; its preview is the search's own list.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from db._library_people_seed import PeopleWorld, new_people_world

from src.config.settings import TritonModelConfig
from src.db.repos.embedding_spaces import SpaceRow, list_spaces
from src.db.repos.vectors import VectorRow, insert_vectors
from src.db.session import async_session_factory
from src.domain.embedding_spaces import Role, Target
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_organise import PageQuery
from src.schemas.curation.library_rules import (
    LibraryRule,
    RulePreviewRequest,
    SearchSaveRequest,
    SmartAlbumWrite,
)
from src.schemas.curation.library_search import SearchQuery
from src.services.embedding_spaces import text_towers
from src.services.library import search, smart_albums
from src.services.projects.store import run_repo


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

pytestmark = pytest.mark.db

PHOTOS = 60
PAGE = 50
TILT_STEP = 0.004
FIRST_COSINE = 0.99
"""Photo ``n`` has the cosine ``FIRST_COSINE - TILT_STEP * n`` (0.75 at the last photo) to the word."""
SPACE_MARKER = {'pe': 'pe_core', 'mobileclip': 'mobileclip'}
"""What the space key of a library of each encoder starts with."""


class _Tower:
    """A text tower that answers every query with the unit vector of axis 0."""

    def __init__(self, text_model: str, dim: int) -> None:
        self.text_model = text_model
        self._dim = dim

    def ensure_text_ready(self) -> bool:
        return True

    def encode_text(self, queries: list[str]) -> np.ndarray:
        out = np.zeros((len(queries), self._dim), np.float32)
        out[:, 0] = 1.0
        return out


class Lab:
    """A library under one encoder, with ``PHOTOS`` photos, their frame vectors and their state rows."""

    def __init__(self, pg: Any, encoder: str, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', encoder)
        self.w: PeopleWorld = new_people_world(pg)

        async def read() -> SpaceRow:
            spaces = await run_repo(
                'read the spaces', list_spaces, self.w.project, target=Target.FRAME
            )
            return next(s for s in spaces if s.role == Role.PRIMARY.value)

        self.space = asyncio.run(read())
        self.dim = int(self.space.dim)
        with self.w.bound():
            resolved = asyncio.run(search.frame_space())
        assert resolved.triton_text_model is not None
        tower = _Tower(resolved.triton_text_model, self.dim)
        monkeypatch.setattr(text_towers, 'clip_text_encoder', lambda: tower)
        self.encoder = search.TextEncoder(get=lambda _space: tower, executor=None)
        self.keys = [self.w.photo(n) for n in range(PHOTOS)]
        self._store_vectors()
        # each photo of the library has its photo_state row from the insert (store_states): date it
        self.w.sql(
            "UPDATE photo_state SET taken_local = TIMESTAMP '2020-01-01' + photo_key * interval '1 hour', "
            'revision = photo_key, updated_at = now() WHERE project_id = %s',
            self.w.project,
        )

    def _vector(self, n: int) -> list[float]:
        cosine = FIRST_COSINE - TILT_STEP * n
        v = np.zeros(self.dim, np.float32)
        v[0] = cosine
        v[1] = float(np.sqrt(1 - cosine**2))
        return [float(x) for x in v]

    def _store_vectors(self) -> None:
        rows = [VectorRow(key, self._vector(n)) for n, key in enumerate(self.keys)]

        async def put(session: Any) -> None:
            assert self.w.record.lock_key is not None
            await insert_vectors(session, self.w.project, self.w.record.lock_key, self.space, rows)

        self.w.run(put)

    def run(self, fn: Callable[[Any], Awaitable[Any]]) -> Any:
        """``fn(session)`` with the project bound and the test's engine, outside any transaction."""

        async def go() -> Any:
            with self.w.bound():
                async with async_session_factory()() as session:
                    return await fn(session)

        return asyncio.run(go())

    def image_ids(self) -> list[str]:
        """The wire ids of the photos, photo 0 first."""
        rows = self.w.sql(
            'SELECT image_id FROM photos WHERE project_id = %s ORDER BY photo_key', self.w.project
        )
        return [to_wire(r[0]) for r in rows]


@pytest.fixture(params=['pe', 'mobileclip'])
def lab(request: pytest.FixtureRequest, pg: Any, bound_async_engine: Any, monkeypatch: Any) -> Lab:
    return Lab(pg, request.param, monkeypatch)


def _words_search(lab: Lab, limit: int = PAGE, **more: Any) -> Any:
    return lab.run(
        lambda s: search.search_library(
            s, lab.w.project, SearchQuery(q='beach', limit=limit, **more), lab.encoder
        )
    )


def _save(lab: Lab, title: str = 'Beach', **more: Any) -> Any:
    return lab.run(
        lambda s: smart_albums.save_search(
            s, lab.w.project, SearchSaveRequest(title=title, q='beach', **more)
        )
    )


def test_the_library_is_on_the_encoder_the_test_asked_for(lab: Lab) -> None:
    marker = SPACE_MARKER[TritonModelConfig.CORE_ENCODER]
    assert lab.space.space_key.startswith(marker), lab.space.space_key


def test_reopening_a_saved_search_gives_the_same_first_50_photos_as_the_search(lab: Lab) -> None:
    found = _words_search(lab)
    assert len(found.photos) == PAGE
    saved = _save(lab)
    assert saved.kind == 'saved_search'
    reopened = lab.run(
        lambda s: search.search_library(
            s, lab.w.project, SearchQuery(smart_album=saved.smart_album_id, limit=PAGE), lab.encoder
        )
    )
    assert [p.image_id for p in reopened.photos] == [p.image_id for p in found.photos]
    assert [p.image_id for p in found.photos] == lab.image_ids()[:PAGE]
    assert reopened.total == found.total


def test_a_saved_search_shows_in_the_album_list_without_a_count(lab: Lab) -> None:
    saved = _save(lab)
    plain = lab.run(
        lambda s: smart_albums.create_smart_album(
            s,
            lab.w.project,
            SmartAlbumWrite(
                title='Everything',
                kind='smart_album',
                rule=LibraryRule.model_validate(
                    {'match': 'all', 'rules': [{'field': 'archived', 'op': 'is', 'value': False}]}
                ),
            ),
        )
    )
    listed = lab.run(lambda s: smart_albums.list_smart_albums(s, lab.w.project, PageQuery()))
    by_id = {a.smart_album_id: a for a in listed.smart_albums}
    assert listed.total == 2
    search_row, plain_row = by_id[saved.smart_album_id], by_id[plain.smart_album_id]
    assert (search_row.kind, search_row.count, search_row.count_unknown) == (
        'saved_search',
        0,
        True,
    )
    assert (plain_row.count, plain_row.count_unknown) == (PHOTOS, False)


def test_a_rule_with_a_meaning_search_previews_through_search(lab: Lab) -> None:
    # the preview serves the search's first page at the search's own page size
    found = _words_search(lab, limit=search.DEFAULT_PAGE)
    rule = LibraryRule.model_validate(
        {'match': 'all', 'rules': [{'field': 'meaning', 'op': 'matches', 'value': 'beach'}]}
    )
    preview = lab.run(
        lambda s: smart_albums.preview_rule(
            s, lab.w.project, RulePreviewRequest(rule=rule), lab.encoder
        )
    )
    assert (preview.count, preview.count_unknown) == (found.total, found.total_unknown)
    assert [p.image_id for p in preview.photos] == [p.image_id for p in found.photos]
