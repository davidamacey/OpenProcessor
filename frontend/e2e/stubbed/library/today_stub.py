"""Stub data for today's card on the library's first screen: the day's memories with the served
reason, the day's photos, birthdays, album suggestions and a memory that is still collecting.

Bodies come from the examples of the generated library wire models through
`fixtures.wire.library_model`, so a backend rename fails the stub instead of leaving it speaking
the old wire. `serve_today(stub)` serves everything `serve_memories` serves (the library shell, the
memory routes) plus `GET {L}/today`, the opened mark and the two answers to an album suggestion;
it returns the `TodayData` a test reads to know what was written.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.wire import library_model as model
from memories_stub import L, Memories, serve_memories


REASONS = ('5 years ago this week', 'A holiday this week', 'Ana turns 7 on Friday')
ALBUMS = (
    ('Easter 2026', '2026-04-03', '2026-04-06', 31),
    ('Midsummer 2026', '2026-06-19', '2026-06-21', 58),
)


@dataclass
class TodayData:
    """What `serve_today` serves; tests read and change it."""

    memories: Memories
    body: dict[str, Any] = field(default_factory=dict)
    writes: list[tuple[str, str]] = field(default_factory=list)
    refused: set[str] = field(default_factory=set)


def today_body(memories: Memories, *, albums: int = 2) -> dict[str, Any]:
    cards = [c for c in memories.cards if c['stage'] == 'ready'][:3]
    draft = model('MemoryCard', **{**memories.cards[0], 'memory_id': 'mem-draft', 'stage': 'draft'})
    return model(
        'Today',
        memories=[
            model('TodayMemory', memory=c, reason=REASONS[i % len(REASONS)], years=i + 1)
            for i, c in enumerate(cards)
        ],
        day='2026-06-12',
        featured=memories.featured[:3],
        birthdays=[
            model('TodayBirthday', person_id='per-ana', name='Ana', turns=7, label='Ana turns 7')
        ],
        album_suggestions=[
            model(
                'CalendarAlbumCard',
                smart_album_id=f'alb-{i + 1}',
                title=title,
                calendar_event=model(
                    'CalendarEventRow',
                    summary=title,
                    start=f'{start}T00:00:00Z',
                    end=f'{end}T00:00:00Z',
                    all_day=True,
                ),
                photo_count=n,
                cover_url=f'{L}/photos/{memories.candidates[i]["image_id"]}/thumbnail',
            )
            for i, (title, start, end, n) in enumerate(ALBUMS[:albums])
        ],
        collecting=draft,
    )


def empty_body(memories: Memories) -> dict[str, Any]:
    return model(
        'Today',
        memories=[],
        day='2026-06-12',
        featured=[],
        birthdays=[],
        album_suggestions=[],
        collecting=None,
    )


def serve_today(stub: Any, *, albums: int = 2, **kw: Any) -> TodayData:
    """Serve the library, the memory routes and `GET {L}/today`."""
    memories = serve_memories(stub, **kw)
    data = TodayData(memories, today_body(memories, albums=albums))
    stub.on('GET', r'/library/today$', lambda _r, _m: data.body)

    def opened(_r: Any, m: Any) -> Any:
        data.writes.append(('OPENED', m.group(1)))
        return 204, ''

    stub.on('POST', r'/library/memories/([^/]+)/opened$', opened)

    def answer(verb: str) -> Any:
        def run(_r: Any, m: Any) -> Any:
            album_id = m.group(1)
            data.writes.append((verb, album_id))
            if album_id in data.refused:
                return 409, {'detail': 'That entry is no longer in your calendar.'}
            return model('SmartAlbum', smart_album_id=album_id, state='saved')

        return run

    stub.on('POST', r'/library/calendar/albums/([^/]+)/save$', answer('SAVE'))
    stub.on('POST', r'/library/calendar/albums/([^/]+)/dismiss$', answer('DISMISS'))
    return data
