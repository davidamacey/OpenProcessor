"""Views of the Vehicles list and of one vehicle's sightings, served from `library/plate_text_stub.py`
(the stub of `library/test_plates.py`). Only the vehicles' own reads are held or failed in `loading`
and `failed`, so the shell mounts first. `build()` is called by `states.all_views()`; it imports
`states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


OWN_READS = r'/vehicles(/|\?|$)'


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load, degraded = states.State, states.View, states.load, states.degraded
    plates = load('library.plate_text_stub')
    data = load('library.stub_data')

    def served(**kw: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            plates.serve_plates(stub, plates.Plates(**kw))

        return run

    def three_states(ready: str, serve: Callable[[Any], None], *extra: Any) -> tuple[Any, ...]:
        return (
            State('full', serve, ready),
            *extra,
            State('loading', degraded(serve, fail=False, only=OWN_READS), None),
            State(
                'failed',
                degraded(serve, fail=True, only=OWN_READS),
                '[data-testid=error-state]',
                expects_failures=True,
            ),
        )

    return [
        View(
            'library-vehicles',
            f'{data.LIBRARY_URL}/vehicles',
            three_states(
                '[data-testid=vehicle-card]',
                served(),
                State('empty', served(vehicles=[]), '[data-testid=empty-state]'),
            ),
        ),
        View(
            'library-vehicle',
            f'{data.LIBRARY_URL}/vehicles/veh-1',
            three_states('[data-testid=vehicle-sighting]', served()),
        ),
    ]
