"""Stub data for the memory screens: memories with chapters of photos drawn as small pictures (no
real photo is ever used), today's featured photos, each memory's slideshow timeline, the music
library and renders that finish after a few reads.

Bodies are built from the examples of the generated library wire models
(`contracts/openapi/library_models.json`) through `fixtures.wire.library_model`: an override key a model lacks
raises, so a backend rename fails the stub instead of leaving it speaking the old wire.

`serve_memories(stub)` serves the library shell (`stub_data.serve_library`) and the memory, featured,
music and render routes; it returns the `Memories` a test reads to know what is on screen and what
was written. A test overrides a route with a later `stub.on(...)`.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


# The shared library stubs sit beside this file; the audit loads this module as `library.memories_stub`.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.contract import job
from fixtures.wire import library_model as model
from stub_data import LIBRARY_PREFIX, LIBRARY_URL, serve_library
from stub_video import MEDIA, _ranged


L = f'{LIBRARY_PREFIX}/library'
MEMORY_URL = f'{LIBRARY_URL}/memories'
MUSIC_URL = f'{LIBRARY_URL}/music'

# Shapes of the drawn photos: three landscape, one portrait, one wide, one square.
ASPECTS = (1.5, 1.778, 0.667, 1.333, 1.778, 1.0)
SKY = ('#9ec5e8', '#f2c9a0', '#b7a6d9', '#a6d9c0', '#e8b4b4', '#c9d68f')
GROUND = ('#4f7a5a', '#8a6a4a', '#5a5f86', '#3f6f78', '#7a4a52', '#6f7f3f')

TITLES = (
    ('trip', 'Lisbon, June 2026', '5 days', 'warm', 'suggested', True),
    ('on_this_day', 'This day in 2023', None, 'calm', 'suggested', True),
    ('person', 'Ana through the years', '12 years', 'warm', 'suggested', False),
    ('holiday', 'Midsummer', '3 days', 'upbeat', 'saved', False),
    ('period', 'October 2026', '212 photos', None, 'saved', False),
    ('theme', 'Beach days', None, 'upbeat', 'dismissed', False),
)
CHAPTERS = ('Arrival', 'The old town', 'By the water')
STARTER = (
    ('Dawn', 'A. Artist', 'CC0', 142.0, 96.0, 'calm'),
    ('Slow river', 'B. Player', 'Public domain', 188.5, 72.0, 'calm'),
    ('Morning market', 'C. Composer', 'CC BY 4.0', 121.0, 104.0, 'warm'),
    ('Open road', 'D. Duo', 'CC0', 96.0, 128.0, 'upbeat'),
    ('Home movie', 'E. Ensemble', 'CC0', 203.0, None, None),
)
DEFAULT_MIX = {'start_s': 0.0, 'gain_db': -3.0, 'fade_in_s': 1.0, 'fade_out_s': 2.5}


def picture(image_id: str, aspect: float) -> str:
    """A drawn landscape in the photo's own shape: sky, sun, two hills."""
    k = sum(map(ord, image_id))
    sky, ground = SKY[k % len(SKY)], GROUND[(k // 3) % len(GROUND)]
    w, h = (600, round(600 / aspect)) if aspect >= 1 else (round(600 * aspect), 600)
    sun_x, sun_y = w * (0.25 + (k % 5) * 0.12), h * 0.28
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
        f'<rect width="{w}" height="{h}" fill="{sky}"/>'
        f'<circle cx="{sun_x:.0f}" cy="{sun_y:.0f}" r="{h * 0.09:.0f}" fill="#fff6d6"/>'
        f'<path d="M0 {h * 0.78:.0f} Q {w * 0.3:.0f} {h * 0.5:.0f} {w * 0.6:.0f} {h * 0.74:.0f} '
        f'T {w} {h * 0.66:.0f} V {h} H0Z" fill="{ground}" opacity="0.9"/>'
        f'<path d="M0 {h * 0.9:.0f} Q {w * 0.5:.0f} {h * 0.7:.0f} {w} {h * 0.88:.0f} V {h} H0Z" '
        f'fill="#2d3b34"/></svg>'
    )


def photo(image_id: str, aspect: float, **over: Any) -> dict[str, Any]:
    """One `MemoryPhoto`."""
    return model(
        'MemoryPhoto',
        image_id=image_id,
        aspect=aspect,
        thumbnail_url=f'{L}/photos/{image_id}/thumbnail',
        thumbhash=None,
        alt=f'A photo from {image_id}',
        **{'role': 'member', 'caption': None, **over},
    )


@dataclass
class Memories:
    """What `serve_memories` serves; tests read and change it."""

    cards: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, dict[str, Any]] = field(default_factory=dict)
    timelines: dict[str, dict[str, Any]] = field(default_factory=dict)
    aspects: dict[str, float] = field(default_factory=dict)
    featured: list[dict[str, Any]] = field(default_factory=list)
    tracks: list[dict[str, Any]] = field(default_factory=list)
    suggested_id: str | None = None
    # The statuses `GET {L}/renders/{id}` answers, one per read; the last repeats.
    render_script: list[str] = field(default_factory=lambda: ['queued', 'running', 'done'])
    renders: dict[str, dict[str, Any]] = field(default_factory=dict)
    render_reads: dict[str, int] = field(default_factory=dict)
    writes: list[tuple[str, str, Any]] = field(default_factory=list)
    # The photos `GET .../candidates` serves, and the statuses the refresh job answers, one per read.
    candidates: list[dict[str, Any]] = field(default_factory=list)
    job_script: list[str] = field(default_factory=lambda: ['running', 'completed'])
    job_reads: int = 0
    # True makes `title_draft/use` answer 409 `title_facts_changed`.
    draft_stale: bool = False
    # Served page length of the memories list (all in one page when None) and what it was asked.
    page_size: int | None = None
    list_requests: list[dict[str, list[str]]] = field(default_factory=list)
    # Reads of `GET {L}/music/{id}/audio` answered 409 `playable_not_ready` before the bytes are
    # served, per track (a starter track the server is still downloading).
    audio_not_ready: dict[str, int] = field(default_factory=dict)
    audio_reads: dict[str, int] = field(default_factory=dict)


def make_memory(n: int, count: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """The card and the detail of memory `n`, with three chapters of photos."""
    kind, title, subtitle, mood, state, is_new = TITLES[n % len(TITLES)]
    memory_id = f'mem-{n + 1}'
    chapters, k = [], 0
    for idx, name in enumerate(CHAPTERS):
        photos = []
        for _ in range(2 + idx % 2):
            image_id = f'{memory_id}-p{k + 1}'
            role = 'cover' if k == 0 else ('key' if k % 3 == 0 else 'member')
            photos.append(photo(image_id, ASPECTS[(n + k) % len(ASPECTS)], role=role))
            k += 1
        caption = 'Golden hour from the hill' if idx == 1 else None
        chapters.append(model('MemoryChapter', idx=idx, title=name, caption=caption, photos=photos))
    card = model(
        'MemoryCard',
        memory_id=memory_id,
        kind=kind,
        title=title if n < len(TITLES) else f'{title} ({n + 1})',
        subtitle=subtitle,
        cover_url=chapters[0]['photos'][0]['thumbnail_url'],
        period_start='2026-06-10',
        period_end='2026-06-14',
        photo_count=count if count is not None else k * 20,
        state=state,
        is_new=is_new,
        mood=mood,
    )
    detail = model(
        'Memory',
        **card,
        chapters=chapters,
        title_source='template',
        reasons=[model('ReasonItem', label='Photos in this memory', value='14')],
        meanings=[],
        revision=4,
        about=[],
        why=[],
    )
    return card, detail


def graph_memory(
    n: int, kind: str, title: str, about: list[dict[str, str]], why: list[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A memory the knowledge graph made: its card and its detail, with what it is about and
    the sentences that say why it was made."""
    card, detail = make_memory(n)
    card.update(kind=kind, title=title, subtitle=None, state='suggested', is_new=False)
    detail.update(card, about=[model('MemoryAboutFact', **a) for a in about], why=why)
    return card, detail


def add_graph_memories(data: Memories, first: int = 100) -> None:
    """Add a group memory and a last-seen memory, as the graph's nightly build makes them."""
    rows = [
        (
            'group',
            'Ana, Bruno and Carla together',
            [
                {'kind': 'group', 'id': 'grp-1', 'label': 'Ana, Bruno and Carla'},
                {'kind': 'person', 'id': 'person-000', 'label': 'Ana'},
                {'kind': 'event', 'id': 'evt-1', 'label': 'Saturday in Sintra'},
                {
                    'kind': 'place',
                    'id': 'plc-1',
                    'label': 'Sintra',
                    'place': 'locality:2267057',
                },
            ],
            ['The three of you were together on 9 days over 4 years.'],
        ),
        (
            'last_seen',
            'The last time with Ana',
            [
                {'kind': 'person', 'id': 'person-000', 'label': 'Ana'},
                {'kind': 'trip', 'id': 'trip-1', 'label': 'Trip to Porto'},
            ],
            [
                'You last saw Ana 14 months ago.',
                'You were together on most weekends before that.',
            ],
        ),
    ]
    for i, (kind, title, about, why) in enumerate(rows):
        card, detail = graph_memory(first + i, kind, title, about, why)
        data.cards.append(card)
        data.details[card['memory_id']] = detail
        data.timelines[card['memory_id']] = default_timeline(detail, data.tracks)
        for c in detail['chapters']:
            for p in c['photos']:
                data.aspects[p['image_id']] = p['aspect']


def default_timeline(detail: dict[str, Any], tracks: list[dict[str, Any]]) -> dict[str, Any]:
    """The served timeline of a memory: title card, a shot per photo, end card, the first track.
    A photo that is 16:9 or wider than the frame is cropped by its rectangles; a narrower one is
    cut to a 16:9 slice only when it is near the frame's shape, else it stays whole."""
    out_aspect = 1920 / 1080
    shots, at = [], 3.0
    photos = [p for c in detail['chapters'] for p in c['photos']]
    for i, p in enumerate(photos):
        a = p['aspect']
        if a < 0.9:
            rects = ([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0])
        elif a >= out_aspect:
            w = out_aspect / a
            rects = ([0.0, 0.0, w, 1.0], [1.0 - w, 0.0, 1.0, 1.0])
        else:
            h = a / out_aspect
            rects = ([0.0, 0.0, 1.0, h], [0.0, 1.0 - h, 1.0, 1.0])
        shots.append(
            model(
                'TimelineShot',
                image_id=p['image_id'],
                start_s=at,
                duration_s=2.4,
                transition='dissolve' if i % 2 else 'cut',
                transition_s=0.5 if i % 2 else 0.0,
                motion={'from': list(rects[0]), 'to': list(rects[1])},
                chapter_title=None,
                caption='Golden hour by the river' if i == 3 else p['caption'],
            )
        )
        at += 2.4
    music = tracks[0] if tracks else None
    doc = model(
        'TimelineDocument',
        version=1,
        preset='landscape_1080p',
        fps=30,
        music=(
            model('TimelineMusic', track_id=music['track_id'], **DEFAULT_MIX) if music else None
        ),
        title_card=model(
            'TimelineTitleCard', title=detail['title'], subtitle=detail['subtitle'], duration_s=3.0
        ),
        items=shots,
        end_card=model(
            'TimelineEndCard',
            lines=[f'Music: {music["title"]} by {music["artist"]}, {music["licence"]}']
            if music
            else [],
            duration_s=3.0,
        ),
    )
    return model(
        'MemoryTimeline',
        timeline=doc,
        beats=[round(i * 0.6, 2) for i in range(40)],
        preview_urls={p['image_id']: f'{L}/photos/{p["image_id"]}/preview' for p in photos},
        revision=2,
    )


def track(n: int, **over: Any) -> dict[str, Any]:
    title, artist, licence, duration, bpm, mood = STARTER[n % len(STARTER)]
    return model(
        'MusicTrack',
        **{
            'track_id': f'trk-{n + 1}',
            'title': title,
            'artist': artist,
            'licence': licence,
            'duration_s': duration,
            'bpm': bpm,
            'analysed': bpm is not None,
            'mood': mood,
            **over,
        },
    )


def default_memories(n: int = 6, *, tracks: int = 5) -> Memories:
    data = Memories(tracks=[track(i) for i in range(tracks)])
    data.suggested_id = data.tracks[0]['track_id'] if data.tracks else None
    for i in range(n):
        card, detail = make_memory(i)
        data.cards.append(card)
        data.details[card['memory_id']] = detail
        data.timelines[card['memory_id']] = default_timeline(detail, data.tracks)
        for c in detail['chapters']:
            for p in c['photos']:
                data.aspects[p['image_id']] = p['aspect']
    for j in range(6):
        image_id = f'cand-{j + 1}'
        data.aspects[image_id] = ASPECTS[j % len(ASPECTS)]
        data.candidates.append(
            model(
                'MemoryCandidate',
                image_id=image_id,
                aspect=ASPECTS[j % len(ASPECTS)],
                thumbnail_url=f'{L}/photos/{image_id}/thumbnail',
                thumbhash=None,
                alt=f'A photo from the same days, number {j + 1}',
                mark='Screenshot' if j == 2 else None,
            )
        )
    for j in range(4):
        image_id = f'feat-{j + 1}'
        data.aspects[image_id] = ASPECTS[j % len(ASPECTS)]
        data.featured.append(
            model(
                'FeaturedPhoto',
                image_id=image_id,
                aspect=ASPECTS[j % len(ASPECTS)],
                thumbnail_url=f'{L}/photos/{image_id}/thumbnail',
                thumbhash=None,
                alt=f'A photo from {j + 1} years ago',
                years_ago=j + 1,
            )
        )
    return data


KIND_LABELS = {
    'trip': 'Trips',
    'on_this_day': 'On this day',
    'person': 'People',
    'holiday': 'Holidays',
    'period': 'Years and months',
    'theme': 'Themes',
    'group': 'Groups',
    'last_seen': 'Last time together',
}

FACTS_CHANGED = 'This memory changed since your phone read it, so the suggestion was not used.'
STALE = 'This memory changed while you were editing it. Reload and try again.'


def _page(**rows: Any) -> dict[str, Any]:
    (items,) = rows.values()
    return {
        'next_cursor': None,
        'total': len(items),
        'total_capped': False,
        'total_unknown': False,
        **rows,
    }


def _multipart_fields(request: Any) -> dict[str, str]:
    """The text fields of a multipart body, by name (the file part is skipped)."""
    body = request.post_data or ''
    return {
        m.group(1): m.group(2) for m in re.finditer(r'name="([^"]+)"\r\n\r\n([^\r]*)\r\n', body)
    }


def serve_memories(stub: Any, data: Memories | None = None, **kw: Any) -> Memories:
    """Serve a library project and every memory route; returns what is served."""
    serve_library(stub)
    data = data or default_memories(**kw)
    renders = iter(range(1, 10_000))

    def memory_list(request: Any, _m: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        state = query.get('state', [None])[0]
        kind = query.get('kind', [None])[0]
        stage = query.get('stage', ['ready'])[0]
        data.list_requests.append(query)
        of_state = [c for c in data.cards if state in (None, c['state']) and c['stage'] == stage]
        rows = [c for c in of_state if kind in (None, c['kind'])]
        start = int(query.get('cursor', ['0'])[0])
        end = start + data.page_size if data.page_size else len(rows)
        counts: dict[str, int] = {}
        for c in of_state:
            counts[c['kind']] = counts.get(c['kind'], 0) + 1
        out = {
            **_page(memories=[dict(c) for c in rows[start:end]]),
            'total': len(rows),
            'kinds': [
                model('MemoryKindCount', kind=k, label=KIND_LABELS.get(k, k), count=n)
                for k, n in counts.items()
            ],
        }
        out['next_cursor'] = str(end) if end < len(rows) else None
        for c in rows[start:end]:
            c['is_new'] = False
        return out

    stub.on('GET', r'/library/memories$', memory_list)

    def detail_of(match: Any) -> dict[str, Any]:
        return data.details[match.group(1)]

    stub.on('GET', r'/library/memories/([^/]+)$', lambda _r, m: detail_of(m))

    def patch(request: Any, m: Any) -> Any:
        body = request.post_data_json
        row = detail_of(m)
        data.writes.append(('PATCH', m.group(1), body))
        if body['expected_revision'] != row['revision']:
            return 409, {'detail': STALE}
        card = next(c for c in data.cards if c['memory_id'] == m.group(1))
        for key in ('title', 'subtitle', 'state'):
            if body.get(key) is not None:
                row[key] = card[key] = body[key]
        if body.get('note') is not None:
            row['note'] = body['note'] or None
        row['revision'] += 1
        return row

    stub.on('PATCH', r'/library/memories/([^/]+)$', patch)

    def title_draft(act: str) -> Any:
        def answer(_r: Any, m: Any) -> Any:
            row = detail_of(m)
            data.writes.append((act.upper(), m.group(1), None))
            draft = row.get('title_draft')
            if not draft or draft['state'] != 'offered':
                return 404, {'detail': {'error': 'not_found', 'message': 'There is no suggestion.'}}
            if act == 'use':
                if data.draft_stale:
                    return 409, {
                        'detail': {'error': 'title_facts_changed', 'message': FACTS_CHANGED}
                    }
                card = next(c for c in data.cards if c['memory_id'] == m.group(1))
                row['title'] = card['title'] = draft['text']
                row['revision'] += 1
            draft['state'] = 'used' if act == 'use' else 'dismissed'
            return row

        return answer

    stub.on('POST', r'/library/memories/([^/]+)/title_draft/use$', title_draft('use'))
    stub.on('POST', r'/library/memories/([^/]+)/title_draft/dismiss$', title_draft('dismiss'))

    def finish(_r: Any, m: Any) -> Any:
        row = detail_of(m)
        data.writes.append(('READY', m.group(1), None))
        card = next(c for c in data.cards if c['memory_id'] == m.group(1))
        row['stage'] = card['stage'] = 'ready'
        row['revision'] += 1
        return row

    stub.on('POST', r'/library/memories/([^/]+)/ready$', finish)

    def refresh(_r: Any, m: Any) -> Any:
        data.writes.append(('REFRESH', m.group(1), None))
        data.job_reads = 0
        return {
            'kind': 'library_memory_refresh',
            'kind_label': 'Memory refresh',
            'id': 'job-refresh',
            'label': 'Memory refresh',
            'started_at': None,
        }

    stub.on('POST', r'/library/memories/([^/]+)/refresh$', refresh)

    def read_job(_r: Any, _m: Any) -> Any:
        data.job_reads += 1
        status = data.job_script[min(data.job_reads, len(data.job_script)) - 1]
        if status == 'completed':
            for c in data.cards + list(data.details.values()):
                c['n_new_photos'] = 0
        return job('job-refresh', status, kind='library_memory_refresh')

    stub.on('GET', r'/jobs/job-refresh$', read_job)
    stub.on(
        'GET',
        r'/library/memories/([^/]+)/candidates$',
        lambda _r, _m: model(
            'MemoryCandidates', memory_id='mem-1', photos=data.candidates, next_cursor=None
        ),
    )

    def add_photos(request: Any, m: Any) -> Any:
        body = request.post_data_json
        data.writes.append(('ADD', m.group(1), body['image_ids']))
        return detail_of(m)

    def remove_photos(request: Any, m: Any) -> Any:
        body = request.post_data_json
        data.writes.append(('REMOVE', m.group(1), body['image_ids']))
        return detail_of(m)

    stub.on('POST', r'/library/memories/([^/]+)/photos$', add_photos)
    stub.on('POST', r'/library/memories/([^/]+)/photos/remove$', remove_photos)
    stub.on('GET', r'/library/memories/([^/]+)/timeline$', lambda _r, m: data.timelines[m.group(1)])

    def put_timeline(request: Any, m: Any) -> Any:
        body = request.post_data_json
        data.writes.append(('PUT', m.group(1), body))
        current = data.timelines[m.group(1)]
        if body['expected_revision'] != current['revision']:
            return 409, {'detail': STALE}
        current['timeline'] = body['timeline']
        current['revision'] += 1
        return current

    stub.on('PUT', r'/library/memories/([^/]+)/timeline$', put_timeline)
    stub.on('GET', r'/library/featured$', lambda _r, _m: {'photos': data.featured})

    # Music
    stub.on('GET', r'/library/music$', lambda _r, _m: {'tracks': data.tracks})

    def upload(request: Any, _m: Any) -> Any:
        fields = _multipart_fields(request)
        data.writes.append(('POST', 'music', fields))
        made = track(
            len(data.tracks),
            track_id=f'trk-up-{len(data.tracks) + 1}',
            title=fields['title'],
            artist=fields['artist'],
            licence=fields['licence'],
            mood=fields.get('mood') or None,
            analysed=False,
            bpm=None,
        )
        data.tracks.append(made)
        return 201, made

    stub.on('POST', r'/library/music$', upload)

    def delete_track(_r: Any, m: Any) -> Any:
        data.tracks[:] = [t for t in data.tracks if t['track_id'] != m.group(1)]
        data.writes.append(('DELETE', m.group(1), None))
        return 204, ''

    stub.on('DELETE', r'/library/music/([^/]+)$', delete_track)
    # The player's <audio> element reads this on mount; the stub serves no sound, only the route.
    stub.on('GET', r'/library/music/([^/]+)/audio$', (200, b'', 'audio/mpeg'))
    stub.on(
        'GET',
        r'/library/memories/([^/]+)/music/suggested$',
        lambda _r, _m: {
            'track': next((t for t in data.tracks if t['track_id'] == data.suggested_id), None)
        },
    )

    # Renders
    def start(request: Any, m: Any) -> Any:
        body = request.post_data_json
        data.writes.append(('RENDER', m.group(1), body))
        render_id = f'render-{next(renders)}'
        data.renders[render_id] = {'memory_id': m.group(1), 'preset': body['preset']}
        return 202, model('RenderStarted', render_id=render_id, job_id=f'job-{render_id}')

    stub.on('POST', r'/library/memories/([^/]+)/renders$', start)

    def render_now(schema: str, render_id: str, **over: Any) -> dict[str, Any]:
        """A render as it stands after the reads so far; only a read of the render itself moves it on."""
        n = max(1, data.render_reads.get(render_id, 0))
        status = data.render_script[min(n, len(data.render_script)) - 1]
        done = status == 'done'
        return model(
            schema,
            render_id=render_id,
            status=status,
            duration_s=19.2 if done else None,
            size_bytes=4_800_000 if done else None,
            file_url=f'{L}/renders/{render_id}/file' if done else None,
            encoder='cpu' if status != 'queued' else None,
            **over,
        )

    def read_render(_r: Any, m: Any) -> Any:
        render_id = m.group(1)
        data.render_reads[render_id] = data.render_reads.get(render_id, 0) + 1
        return render_now('Render', render_id)

    def memory_renders(_r: Any, m: Any) -> Any:
        made = [(i, r) for i, r in data.renders.items() if r['memory_id'] == m.group(1)]
        return model(
            'MemoryRenders',
            renders=[
                render_now('MemoryRender', i, preset=r['preset'], job_id=f'job-{i}')
                for i, r in reversed(made)
            ],
        )

    stub.on('GET', r'/library/renders/([^/]+)$', read_render)
    stub.on('GET', r'/library/memories/([^/]+)/renders$', memory_renders)
    stub.on(
        'GET',
        r'/jobs/(job-render-\d+)$',
        lambda _r, m: job(
            m.group(1),
            'failed',
            kind='library_render',
            error_message='rendering took too long',
        ),
    )

    def handle_media(route: Any) -> None:
        path = urlparse(route.request.url).path
        if re.search(r'/library/renders/[^/]+/file$', path):
            _ranged(route, (MEDIA / 'clip.webm').read_bytes(), 'video/webm')
            return
        audio = re.search(r'/library/music/([^/]+)/audio$', path)
        if audio:
            track_id = audio.group(1)
            n = data.audio_reads[track_id] = data.audio_reads.get(track_id, 0) + 1
            if n <= data.audio_not_ready.get(track_id, 0):
                route.fulfill(
                    status=409,
                    content_type='application/json',
                    body=json.dumps(
                        {
                            'detail': {
                                'error': 'playable_not_ready',
                                'message': 'the starter track is being fetched; try again soon',
                            }
                        }
                    ),
                )
                return
            _ranged(route, (MEDIA / 'clip.webm').read_bytes(), 'audio/webm')
            return
        found = re.search(r'/library/photos/([^/]+)/(thumbnail|preview)$', path)
        if found:
            image_id = found.group(1)
            route.fulfill(
                status=200,
                content_type='image/svg+xml',
                body=picture(image_id, data.aspects.get(image_id, 1.5)),
            )
            return
        route.fallback()

    stub.page.route(f'**{stub.api_prefix}/**', handle_media)
    return data
