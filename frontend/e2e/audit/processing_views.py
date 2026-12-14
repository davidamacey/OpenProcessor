"""The processing settings screen (photo stages, the video choice), served from the stub of
`stubbed/test_processing.py`. `build()` is called by `states.all_views()`; it imports `states` at
call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from typing import Any


READY = '[data-testid=video-processing-custom]'


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load, degraded = states.State, states.View, states.load, states.degraded
    screens = load('test_processing')
    ingest = load('test_bulk_ingest')

    def serve(stub: Any) -> None:
        ingest._base(stub)
        screens._video_routes(stub)
        stub.on('GET', r'/processing$', screens._view())

    own = r'/processing(/video)?$'
    return [
        View(
            'settings-processing',
            '/p/default/settings/processing',
            (
                State('full', serve, READY),
                State('loading', degraded(serve, fail=False, only=own), None),
                State(
                    'failed',
                    degraded(serve, fail=True, only=own),
                    '[data-testid=error-state]',
                    expects_failures=True,
                ),
            ),
        )
    ]
