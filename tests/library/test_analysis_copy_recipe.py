"""The analysis copy's recipe is part of its file name: a ready copy an older recipe made is not the file the
analysis reads, and it is replaced once (``analyse_ports._Db``), never again for the same recipe."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.domain import video_keys
from src.services.library.video import analyse_ports, lifecycle
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.services.library.video.lifecycle import PlayableState

PROJECT = uuid.UUID(int=1)
IMAGE = uuid.UUID(int=2)
PROJECT_KEY = 70
PLAYABLE_KEY = 126
FOLDER = video_keys.playable_folder(PROJECT_KEY, IMAGE, 'analysis', PLAYABLE_KEY)


class Store:
    def __init__(self, *keys: str) -> None:
        self.keys = set(keys)
        self.deleted: list[str] = []

    def exists(self, key: str) -> bool:
        return key in self.keys

    def delete_prefix(self, prefix: str) -> int:
        self.deleted.append(prefix)
        return 1


class World:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        store: Store,
        state: PlayableState = 'ready',
        prepared_as: PlayableState = 'preparing',
    ) -> None:
        self.store = store
        self.removed_rows: list[int] = []
        self.prepared = 0
        view = lifecycle.PlayableView(state, PLAYABLE_KEY)

        @asynccontextmanager
        async def session() -> AsyncIterator[object]:
            yield object()

        async def view_of_video(*_a: Any, **_k: Any) -> lifecycle.PlayableView:
            return view

        async def prepare(*_a: Any, **_k: Any) -> lifecycle.PlayableView:
            self.prepared += 1
            return lifecycle.PlayableView(prepared_as, PLAYABLE_KEY + 1)

        async def delete(_session: object, key: int) -> bool:
            self.removed_rows.append(key)
            return True

        monkeypatch.setattr(analyse_ports.lifecycle, 'view_of_video', view_of_video)
        monkeypatch.setattr(analyse_ports.lifecycle, 'prepare', prepare)
        monkeypatch.setattr(analyse_ports.playables, 'delete', delete)
        monkeypatch.setattr(analyse_ports, 'async_session_factory', lambda: None)
        self.db = analyse_ports._Db(
            fake_job_context(SimpleNamespace(session=session)),
            PROJECT, IMAGE, 1, PROJECT_KEY, store,
        )  # fmt: skip
        monkeypatch.setattr(
            self.db,
            '_facts',
            SimpleNamespace(
                photo_key=9,
                width=640,
                height=360,
                rotation_deg=0,
                frame_rate=30.0,
                size_bytes=1,
                duration_s=2.0,
            ),
        )


CURRENT = video_keys.analysis_file(FOLDER)
OLD = f'{FOLDER}/analysis.mp4'


@pytest.mark.asyncio
async def test_a_ready_copy_of_an_older_recipe_is_not_the_copy_the_analysis_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not await World(monkeypatch, Store(OLD)).db.analysis_copy_ready()
    assert await World(monkeypatch, Store(CURRENT)).db.analysis_copy_ready()


@pytest.mark.asyncio
async def test_a_copy_of_an_older_recipe_is_removed_and_made_again_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, Store(OLD))
    assert await world.db.request_analysis_copy() == 'preparing'
    assert (world.store.deleted, world.removed_rows, world.prepared) == (
        [FOLDER],
        [PLAYABLE_KEY],
        1,
    )


@pytest.mark.asyncio
async def test_a_copy_of_the_current_recipe_is_never_made_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine's refusal of the copy is final for the recipe: asking again leaves the copy in place."""
    world = World(monkeypatch, Store(CURRENT))
    await world.db.request_analysis_copy()
    assert (world.store.deleted, world.removed_rows) == ([], [])


@pytest.mark.asyncio
async def test_a_copy_still_preparing_is_not_taken_for_a_stale_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(monkeypatch, Store(), state='preparing')
    await world.db.request_analysis_copy()
    assert (world.store.deleted, world.removed_rows) == ([], [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('prepared_as', 'answer'),
    [('ready', 'ready'), ('preparing', 'preparing'), ('failed', 'failed')],
)
async def test_the_request_says_where_the_copy_stands(
    monkeypatch: pytest.MonkeyPatch, prepared_as: PlayableState, answer: str
) -> None:
    world = World(monkeypatch, Store(), state='failed', prepared_as=prepared_as)
    assert await world.db.request_analysis_copy() == answer
