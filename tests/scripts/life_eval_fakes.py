"""Fakes of the chapter 8 memories evaluation kit's API (``tests/scripts/test_memories_life_eval.py`` and
``test_memories_life_late_eval.py``): a library over a prepared work folder, with the routes the rows read."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench import _eval_life_data as data, library_eval_memories as mem


if TYPE_CHECKING:
    from pathlib import Path


SERIES = 91  # 45 event series of 45 photos and 46 small ones of 8, as chapter 5's kit makes them
SEED = 3


def manifest() -> list[dict[str, Any]]:
    photos: list[dict[str, Any]] = []
    for k in range(SERIES):
        big = k % 2 == 0
        for i in range(45 if big else 8):
            face = i < (25 if big else 8)
            kind = 'face' if face else ('utility' if big and i < 28 else 'fill')
            identity = f'id{(k * 7 + i) % 60}' if face else None
            photos.append(
                {
                    'file': f'{len(photos):06d}.jpg',
                    'series': k,
                    'kind': kind,
                    'identity': identity,
                    'excluded': identity is not None and int(identity[2:]) % 2 == 0,
                    'main_box': None,
                }
            )
    return photos


def by_bar(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r['bar']: r for r in rows}


class Stack:
    """A fake API over a prepared library: ingest gives ids, the albums hold what the product would."""

    def __init__(self, work: Path) -> None:
        life_manifest = json.loads((work / 'life_manifest.json').read_text())
        self.photos: list[dict[str, Any]] = life_manifest['photos']
        self.plan = life_manifest['plan']
        self.windows = data.windows_of((work / 'calendar.ics').read_text())
        self.albums: dict[str, int] = {}
        self.extra: dict[int, set[str]] = {}
        self.drop: set[str] = set()
        self.entries = {k: f'entry{k}' for k in range(SERIES)}
        self.missing_route = False
        self.flagged: set[str] = set()  # ids whose photo detail says a rule excludes them
        self.root = str(work)
        self.memories_enabled = True
        self.calls: list[str] = []  # the order of the calls the rows' setup is judged by

    def _guard_build(self) -> None:
        """The product answers 409 ``memories_disabled`` to a build while the library setting is off."""
        if not self.memories_enabled:
            request = httpx.Request('POST', 'http://stack/library/memories/build')
            response = httpx.Response(409, json={'detail': 'memories_disabled'}, request=request)
            raise httpx.HTTPStatusError('off', request=request, response=response)
        self.calls.append('build')

    def _id(self, file: str) -> str:
        return hashlib.md5(file.encode(), usedforsecurity=False).hexdigest()  # the product's 32 hex

    def _album(self, k: int) -> set[str]:
        held = {
            self._id(p['file'])
            for p in self.photos
            if p['series'] == k and p['group'] in ('base', 'edge') and data.eligible(p)
        }
        return (held | self.extra.get(k, set())) - self.drop

    def _calendar_events(self, lo: str, hi: str) -> dict[str, Any]:
        rows = [
            {
                'calendar_event_id': self.entries[k],
                'start': self.windows[k][0].isoformat(),
                'event_type': 'default',
            }
            for k in sorted(self.entries)
            if lo <= self.windows[k][0].date().isoformat() <= hi
        ]
        return {'events': rows, 'next_cursor': None}

    def get(self, path: str, **params: Any) -> Any:
        answers: dict[str, Any] = {
            '/library/meanings/status': {'state': 'on'},
            '/library/settings': {'memories_enabled': self.memories_enabled, 'revision': 7},
            '/library/calendar/accounts': {'accounts': []},
            '/library/timeline/buckets': {'buckets': [{'key': '2019-02'}], 'undated_count': 0},
        }
        if path in answers:
            return answers[path]
        if path.startswith('/jobs'):
            return {'status': 'completed', 'items': [], 'next_cursor': None}
        if path.startswith('/library/photos/'):
            flagged = path.rsplit('/', maxsplit=1)[-1] in self.flagged
            return {'faces': [], 'excluded_by': ['rule'] if flagged else []}
        if path.endswith('/sources'):
            return {'sources': [{'source_id': 's', 'enabled': True}]}
        if path == '/library/calendar/events':
            return self._calendar_events(params['from'], params['to'])
        if path.endswith('/photos'):
            k = self.albums[path.split('/')[-2]]
            return {'photos': [{'image_id': i} for i in self._album(k)], 'next_cursor': None}
        raise AssertionError(path)

    def post(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/library/memories/build':
            self._guard_build()
        if path == '/ingest/image':
            file = body['path'].removeprefix(self.root + '/')
            return {'status': 'success', 'image_id': self._id(file)}
        if path == '/library/calendar/albums':
            if self.missing_route:
                request = httpx.Request('POST', 'http://stack' + path)
                response = httpx.Response(404, json={'detail': 'Not Found'}, request=request)
                raise httpx.HTTPStatusError('x', request=request, response=response)
            k = next(k for k, e in self.entries.items() if e == body['calendar_event_id'])
            self.albums[f'album{k}'] = k
            return {'smart_album_id': f'album{k}', 'state': 'saved'}
        return {'id': 'job', 'sweep_job_id': None}

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/library/settings':
            assert body['expected_revision'] == 7
            self.memories_enabled = body['memories_enabled']
            self.calls.append('on' if self.memories_enabled else 'off')
        return {}

    def post_file(self, path: str, name: str, content: bytes) -> Any:
        return {'account_id': 'acc'}


class LateStack(Stack):
    """The fake stack with memories, late ingest, refresh and album suggestions."""

    def __init__(self, work: Path) -> None:
        super().__init__(work)
        self.ingested: set[str] = set()
        self.memories: dict[str, dict[str, Any]] = {}
        self.draft = False
        self.refresh_does_nothing = False
        self.suggest = True
        self.events_run = False
        self.late_missing_from_album: set[str] = set()
        self.traditions: list[str] = []
        self.filters_kind = True
        self.builds_after_ingest = True  # the product starts a meanings build after a late ingest
        self.build_after_end = True  # False: that build started during the ingest, before it ended
        self.member_cap: int | None = None  # a memory holds this many photos (the product's 24)
        self.add_ignored = False  # the product filters every photo a person adds
        self.marked: set[str] = (
            set()
        )  # ids the product counts as utility: a mark, never new to a saved memory
        self.counted_extra: set[str] = (
            set()
        )  # ids of photos the manifest keeps out that the product counts

    def _album(self, k: int) -> set[str]:
        held = {
            self._id(p['file'])
            for p in self.photos
            if p['series'] == k
            and data.eligible(p)
            and (p['group'] in ('base', 'edge') or self._id(p['file']) in self.ingested)
        }
        held -= self.flagged
        return (held | self.extra.get(k, set())) - self.drop - self.late_missing_from_album

    def _pool(self, k: int) -> set[str]:
        """What the product offers a memory of series ``k``: the album and the photos it counts that the manifest keeps out."""
        own = {self._id(p['file']) for p in self.photos if p['series'] == k}
        return self._album(k) | (self.counted_extra & own & self.ingested)

    def _late_ids(self) -> set[str]:
        return {self._id(p['file']) for p in self.photos if p['group'] == 'late'}

    def _memory(self, mid: str) -> dict[str, Any]:
        if not self.memories:
            for k in sorted(self.entries):
                if len([p for p in self.photos if p['series'] == k]) >= mem.EVENT_PHOTOS:
                    self.memories[f'm{k}'] = {
                        'k': k, 'state': 'suggested', 'title': f'Series {k}',
                        'members': self._cap(self._album(k)), 'removed': set(), 'n_new': 0,
                        'n_added': 0,
                    }  # fmt: skip
        return self.memories[mid]

    def _cap(self, pool: set[str]) -> set[str]:
        return pool if self.member_cap is None else set(sorted(pool)[: self.member_cap])

    def _card(self, mid: str) -> dict[str, Any]:
        m = self._memory(mid)
        day = self.windows[m['k']][0].date().isoformat()
        return {
            'memory_id': mid, 'kind': m.get('kind', 'event'), 'state': m['state'], 'stage': 'ready',
            'period_start': day, 'period_end': day, 'photo_count': len(m['members']),
            'n_new_photos': m['n_new'], 'title': m['title'],
        }  # fmt: skip

    def _rebuild(self, mid: str) -> None:
        m = self.memories[mid]
        if m.get('kind') == 'rediscover':
            return  # its own producer rebuilds it
        pool = self._pool(m['k']) - self.marked
        if m['state'] == 'suggested':
            m['members'] = self._cap(pool)
        else:
            m['n_new'] = len(
                (pool & self._late_ids()) - m['members'] - m['removed']
            )  # arrived since

    def _build_status(self) -> str:
        return 'completed'

    def get(self, path: str, **params: Any) -> Any:
        if path == '/jobs' and params.get('kind') == 'library_meanings_build':
            late_in = any(i in self.ingested for i in self._late_ids())
            start = datetime.now(UTC) + timedelta(minutes=1 if self.build_after_end else -60)
            jobs = (
                [{'id': 'b-new', 'status': self._build_status(), 'started_at': start.isoformat()}]
                if (late_in and self.builds_after_ingest)
                else []
            )
            old = {'id': 'b-old', 'status': 'completed', 'started_at': '2020-01-01T00:00:00+00:00'}
            return {'items': [old, *jobs]}
        if path == '/library/memories':
            self._memory('m0')
            if params.get('stage') == 'draft':
                return {'memories': [{'memory_id': 'd', 'stage': 'draft'}] if self.draft else []}
            cards = [self._card(mid) for mid in self.memories]
            if params.get('kind') == 'tradition':
                shown = [
                    {'memory_id': f't{i}', 'kind': 'tradition', 'title': t}
                    for i, t in enumerate(self.traditions)
                ]
                return {'memories': shown if self.filters_kind else cards, 'next_cursor': None}
            return {'memories': cards, 'next_cursor': None}
        if path.endswith('/candidates'):
            m = self._memory(path.split('/')[3])
            pool = sorted(self._pool(m['k']) - m['members'])
            return {
                'memory_id': path.split('/')[3],
                'photos': [
                    {'image_id': i, 'mark': 'screenshot' if i in self.marked else None}
                    for i in pool
                ],
                'next_cursor': None,
            }
        if path.startswith('/library/memories/'):
            m = self._memory(path.rsplit('/', 1)[1])
            return {
                **self._card(path.rsplit('/', 1)[1]), 'revision': 1, 'title': m['title'],
                'n_added': m.get('n_added', 0),
                'title_source': 'template',
                'chapters': [{'photos': [{'image_id': i} for i in sorted(m['members'])]}],
            }  # fmt: skip
        if path == '/library/calendar/albums':
            late_series = self.plan['all_late']
            held = {self._id(p['file']) for p in self.photos if p['series'] in late_series}
            seen = self.suggest and self.events_run and bool(held & self.ingested)
            cards = [{'entry': {'calendar_event_id': self.entries[k]}} for k in late_series if seen]
            return {'albums': cards, 'next_cursor': None}
        return super().get(path, **params)

    def post(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/ingest/image':
            out = super().post(path, body)
            self.ingested.add(out['image_id'])
            self.events_run = self.events_run and not body['path'].count('/late/')
            return out
        if path == '/library/events/rebuild':
            self.events_run = True
            return {'id': 'job'}
        if path == '/library/memories/build':
            self._guard_build()
            self._memory('m0')
            for mid in self.memories:
                self._rebuild(mid)
            return {'id': 'job'}
        if path.startswith('/library/memories/'):
            m = self._memory(path.split('/')[3])
            if path.endswith('/photos/remove'):
                m['members'] -= set(body['image_ids'])
                m['removed'] |= set(body['image_ids'])
            elif path.endswith('/photos') and not self.add_ignored:
                added = set(body['image_ids']) - self.flagged  # the product filters a flagged photo
                m['members'] |= added
                m['n_added'] = m.get('n_added', 0) + len(added)
            elif path.endswith('/refresh') and not self.refresh_does_nothing:
                pool = self._pool(m['k']) - self.marked - m['members'] - m['removed']
                room = (
                    None if self.member_cap is None else max(0, self.member_cap - len(m['members']))
                )
                m['members'] |= set(sorted(pool)[:room])
                m['n_new'] = 0
            return {'id': 'job'}
        return super().post(path, body)

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        if path == '/library/settings':
            return super().patch(path, body)
        m = self._memory(path.rsplit('/', 1)[1])
        m['state'], m['title'] = body['state'], body['title']
        return {}
