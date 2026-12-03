"""Views of the Videos list, on `library/stub_video_screens.py`: the videos with their length, the
empty library with its one next step, the grid skeleton while the months load and the failed read.
`build()` is called by `states.all_views()`; it imports `states` at call time because `states`
imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    screens = load('library.stub_video_screens')
    data = load('library.stub_data')
    places = load('library.stub_places_search')

    def empty(stub: Any) -> None:
        data.serve_library(stub, total=0)

    def held(*, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            screens.serve_video_list(stub)
            places.hold(stub, r'/library/timeline/buckets$', fail=fail)

        return run

    video_states = (
        State('full', screens.serve_video_list, '[data-testid=photo-tile]'),
        State('empty', empty, '[data-testid=empty-state]'),
        State('loading', held(fail=False), '[data-testid=grid-skeleton]'),
        State('failed', held(fail=True), '[data-testid=error-state]', expects_failures=True),
    )
    return [View('library-videos', f'{data.LIBRARY_URL}/videos', video_states)]
