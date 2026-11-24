"""Views of the memory screens (lane L-CF2), on `library/memories_stub.py`: the memories list, a
memory with its player and editor, the render dialog and the music page. `build()` is called by
`states.all_views()`; it imports `states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    memories = load('library.memories_stub')
    places = load('library.stub_places_search')

    def served(**kw: Any) -> Callable[[Any], None]:
        return lambda stub: memories.serve_memories(stub, **kw)

    def held(reads: str, *, fail: bool, **kw: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            memories.serve_memories(stub, **kw)
            places.hold(stub, reads, fail=fail)

        return run

    def emptied(stub: Any) -> None:
        memories.serve_memories(stub).cards.clear()

    def no_featured(stub: Any) -> None:
        memories.serve_memories(stub).featured.clear()

    card = '[data-testid=memory-card]'
    reads = r'/library/memories$'
    list_states = (
        State('full', served(), card),
        State('empty', emptied, '[data-testid=empty-state]'),
        State('loading', held(reads, fail=False), '[data-testid=collections-loading]'),
        State(
            'failed',
            held(reads, fail=True),
            '[data-testid=error-state]',
        ),
        State('many', served(n=48), card),
        State('no-featured', no_featured, card),
        State(
            'featured-failed',
            held(r'/library/featured$', fail=True),
            '[data-testid=error-state]',
            expects_failures=True,
        ),
    )
    one = f'{memories.MEMORY_URL}/mem-1'
    player = '[data-testid=memory-player]'

    def press(test_id: str, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(test_id).first.click()
            page.locator(shows).first.wait_for(state='visible', timeout=states.STEP_TIMEOUT_MS)

        return run

    def scripted(*statuses: str) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            memories.serve_memories(stub).render_script = list(statuses)

        return run

    def no_tracks(stub: Any) -> None:
        memories.serve_memories(stub, tracks=0)

    def render_to(shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            press('memory-render', '[data-testid=render-dialog]')(page)
            page.get_by_test_id('render-start').click()
            page.locator(shows).first.wait_for(state='visible', timeout=states.STEP_TIMEOUT_MS)

        return run

    def seek(seconds: float, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id('player-position').fill(str(seconds))
            page.locator(shows).first.wait_for(state='visible', timeout=states.STEP_TIMEOUT_MS)

        return run

    memory_states = (
        State('full', served(), player),
        State('player-crop', served(), player, seek(4, '[data-fit=crop]')),
        State('player-whole-photo', served(), player, seek(8.5, '[data-fit=whole]')),
        State(
            'player-dissolve', served(), player, seek(5.6, '[data-layer=shot] ~ [data-layer=shot]')
        ),
        State('player-caption', served(), player, seek(10.5, '[data-testid=stage-caption]')),
        State('player-end-card', served(), player, seek(22.8, '[data-layer=end]')),
        State(
            'loading',
            held(r'/library/memories/mem-1$', fail=False),
            '[data-testid=memory-loading]',
        ),
        State(
            'failed',
            held(r'/library/memories/mem-1/timeline$', fail=True),
            '[data-testid=error-state]',
        ),
        State('editing', served(), player, press('memory-edit', '[data-testid=memory-editor]')),
        State(
            'editing-no-music',
            no_tracks,
            player,
            press('memory-edit', '[data-testid=music-empty]'),
        ),
        State(
            'editing-music-failed',
            held(r'/library/music$', fail=True),
            player,
            press('memory-edit', '[data-testid=error-state]'),
            expects_failures=True,
        ),
        State(
            'render-dialog',
            served(),
            player,
            press('memory-render', '[data-testid=render-dialog]'),
        ),
        State(
            'render-running',
            scripted('running'),
            player,
            render_to('[data-testid=render-status]'),
        ),
        State(
            'render-failed',
            scripted('failed'),
            player,
            render_to('[data-testid=render-failed]'),
        ),
        State('render-done', served(), player, render_to('[data-testid=render-done]')),
        State(
            'render-stale',
            scripted('running', 'stale'),
            player,
            render_to('[data-testid=render-stale]'),
        ),
    )
    music = '[data-testid=music-page]'

    def music_empty(stub: Any) -> None:
        memories.serve_memories(stub, tracks=0)

    def many_tracks(stub: Any) -> None:
        memories.serve_memories(stub, tracks=40)

    music_states = (
        State('full', served(), '[data-testid=track-title]'),
        State('empty', music_empty, '[data-testid=empty-state]'),
        State('loading', held(r'/library/music$', fail=False), '[data-testid=music-loading]'),
        State('failed', held(r'/library/music$', fail=True), '[data-testid=error-state]'),
        State('many', many_tracks, '[data-testid=track-title]'),
        State(
            'add-dialog',
            served(),
            music,
            press('add-track', '[data-testid=track-dialog]'),
        ),
        State(
            'delete-confirm',
            served(),
            music,
            press('delete-track', '[role=dialog]'),
        ),
    )
    return [
        View('library-memories', memories.MEMORY_URL, list_states),
        View('library-memory', one, memory_states),
        View('library-music', memories.MUSIC_URL, music_states),
    ]
