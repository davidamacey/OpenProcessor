"""The stream users (plan 18 section 6.1): one per persona, holding the event streams open for the whole turn.

Each opens ``{P}/events`` and the global status stream with ``client.get(..., stream=True)`` and reads lines in its greenlet
until the turn ends, bounded by a timeout (``locustfile.StreamUser``).
"""

from __future__ import annotations

from scripts.bench.sqlaudit.load.steps import Persona, get


STEPS = (
    get('/curation/events', 1),
    get('{P}/events', 1),
    get('{P}/pipeline/events', 1),
)

STREAM_TIMEOUT_SECONDS = 7 * 60 + 30
STREAM_USERS_PER_PERSONA = 1

PERSONA = Persona(
    'stream_user', weight=1, users=4 * STREAM_USERS_PER_PERSONA, rate=0.0, steps=STEPS, stream=True
)
