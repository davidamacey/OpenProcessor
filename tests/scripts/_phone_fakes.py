"""A recorded-feed stand-in for the phone routes of the server, shared by the chapter 16 kit tests (lane EK16).

``FakePhoneServer.handler`` is an ``httpx.MockTransport`` handler. It keeps one mark per photo, album and album
member (a later change replaces the earlier mark and moves it to a newer xid, as the ``ON CONFLICT`` upsert of
``INTERFACE.md`` section 4 does), serves them by ``(xid, key1, key2)`` below a horizon, keeps a checkpoint per
kind that only moves forward, and answers ``sync.reset.v1`` for a checkpoint above the horizon or below the floor.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

import httpx

from scripts.bench._phone_store import ALBUM, KINDS, MEMBER, PHOTO, parse_ack


LIB = '/curation/projects/p/library'
DELETE_OF = {PHOTO: 'photo.delete.v2', ALBUM: 'album.delete.v1', MEMBER: 'album_member.delete.v1'}


def photo_row(image_id: str, **over: Any) -> dict[str, Any]:
    return {
        'image_id': image_id, 'aspect': 1.5, 'thumbhash': 'th-' + image_id, 'taken_local': '2020-01-01T10:00:00',
        'favourite': False, 'in_timeline': True, 'badges': [], 'alt': 'photo ' + image_id, **over,
    }  # fmt: skip


class FakePhoneServer:
    def __init__(self) -> None:
        self.xid = 100
        self.next_key = 1
        self.marks: dict[tuple[str, str, str], tuple[int, int, int, str, dict[str, Any]]] = {}
        self.photos: dict[str, dict[str, Any]] = {}
        self.albums: dict[str, dict[str, Any]] = {}
        self.members: dict[str, list[str]] = {}
        self.keys: dict[str, int] = {}
        self.checkpoints: defaultdict[str, dict[str, tuple[int, int, int]]] = defaultdict(
            dict
        )  # by device
        self.floor = 0
        self.devices: set[str] = set()
        self.acks_received: list[list[str]] = []
        self.hidden: set[str] = set()
        self.collapsed: set[str] = (
            set()
        )  # on the feed, not on the timeline: under the top of a stack
        self.always_reset = False
        self.pinned_horizon: int | None = (
            None  # a transaction that has run a long time holds xmin back
        )
        self.ignore_checkpoints = False  # a bug: the feed forgets what it was told

    # ---- the library

    def _key(self, name: str) -> int:
        if name not in self.keys:
            self.keys[name] = self.next_key
            self.next_key += 1
        return self.keys[name]

    def _mark(self, kind: str, wire: tuple[str, str], line: str, data: dict[str, Any]) -> None:
        self.xid += 1
        key = (kind, *wire)
        self.marks[key] = (
            self.xid,
            self._key(wire[0]),
            self._key(wire[1]) if wire[1] else 0,
            line,
            data,
        )

    def add_photo(self, image_id: str, **over: Any) -> None:
        self.photos[image_id] = photo_row(image_id, **over)
        self._mark(PHOTO, (image_id, ''), PHOTO, self.photos[image_id])

    def add_album(self, album_id: str, image_ids: list[str]) -> None:
        self.albums[album_id] = {
            'album_id': album_id,
            'name': album_id,
            'count': len(image_ids),
            'sort': 'position',
        }
        self.members[album_id] = list(image_ids)
        self._mark(ALBUM, (album_id, ''), ALBUM, self.albums[album_id])
        for pos, image_id in enumerate(image_ids):
            self._mark(
                MEMBER,
                (album_id, image_id),
                MEMBER,
                {'album_id': album_id, 'image_id': image_id, 'position': float(pos)},
            )

    def hide(self, image_id: str) -> None:
        self.hidden.add(image_id)
        self._mark(PHOTO, (image_id, ''), 'photo.delete.v2', {'image_id': image_id})
        for album_id, ids in self.members.items():
            if image_id in ids:
                self._mark(
                    MEMBER,
                    (album_id, image_id),
                    'album_member.delete.v1',
                    {'album_id': album_id, 'image_id': image_id},
                )

    def unhide(self, image_id: str) -> None:
        self.hidden.discard(image_id)
        self._mark(PHOTO, (image_id, ''), PHOTO, self.photos[image_id])
        for album_id, ids in self.members.items():
            if image_id in ids:
                self._mark(
                    MEMBER,
                    (album_id, image_id),
                    MEMBER,
                    {
                        'album_id': album_id,
                        'image_id': image_id,
                        'position': float(ids.index(image_id)),
                    },
                )

    def favourite(self, image_id: str) -> None:
        self.photos[image_id] = {**self.photos[image_id], 'favourite': True}
        self._mark(PHOTO, (image_id, ''), PHOTO, self.photos[image_id])

    def visible(self) -> dict[str, dict[str, Any]]:
        return {i: r for i, r in self.photos.items() if i not in self.hidden}

    # ---- the routes

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix(LIB)
        body = json.loads(request.content) if request.content else {}
        if path == '/phone/sync/stream':
            return self.stream(body)
        if path == '/phone/sync/ack':
            return self.ack(request.method, body)
        if m := re.fullmatch(r'/phone/devices/(.+)', path):
            self.devices.add(m.group(1))
            return httpx.Response(200, json={'device_id': m.group(1)})
        return self.view(path, dict(request.url.params))

    def refuse(self, status: int, code: str) -> httpx.Response:
        return httpx.Response(status, json={'detail': {'error': code, 'message': code}})

    def stream(self, body: dict[str, Any]) -> httpx.Response:
        if body['device_id'] not in self.devices:
            return self.refuse(404, 'device_not_found')
        if any(k not in KINDS for k in body['kinds']):
            return self.refuse(422, 'sync_type_unknown')
        xmax = self.xid + 1  # the next xid to be assigned
        horizon = xmax if self.pinned_horizon is None else self.pinned_horizon
        mine = self.checkpoints[body['device_id']]
        ahead = any(c[0] >= xmax for c in mine.values())
        pruned = any(c[0] < self.floor for c in mine.values())
        if body['reset'] or ahead or pruned or self.always_reset:
            return httpx.Response(
                200, content=json.dumps({'type': 'sync.reset.v1', 'data': {}}) + '\n'
            )
        out: list[dict[str, Any]] = []
        for kind in body['kinds']:
            floor = (0, 0, 0) if self.ignore_checkpoints else mine.get(kind, (0, 0, 0))
            rows = sorted(v for k, v in self.marks.items() if k[0] == kind and v[0] < horizon)
            out += [
                {'type': line, 'data': data, 'ack': f'{kind}:{xid}:{k1}:{k2}'}
                for xid, k1, k2, line, data in rows
                if (xid, k1, k2) > floor
            ]
        each = [f'{k}:{horizon}:0:0' for k in body['kinds']]
        out.append(
            {
                'type': 'sync.complete.v1',
                'data': {'horizon': str(horizon), 'acks': each},
                'ack': each[0],
            }
        )
        return httpx.Response(200, content=''.join(json.dumps(x) + '\n' for x in out))

    def ack(self, method: str, body: dict[str, Any]) -> httpx.Response:
        self.xid += (
            1  # a write takes a transaction id: the counter is past an ack at the old horizon
        )
        if method == 'DELETE':
            for kind in body['kinds']:
                self.checkpoints[body['device_id']].pop(kind, None)
            return httpx.Response(204)
        self.acks_received.append(body['acks'])
        for text in body['acks']:
            a = parse_ack(text)
            held = self.checkpoints[body['device_id']]
            if a.order > held.get(a.kind, (-1, 0, 0)):
                held[a.kind] = a.order
        return httpx.Response(204)

    def view(self, path: str, params: dict[str, str]) -> httpx.Response:
        page = {'next_cursor': None, 'total': 0, 'total_capped': False, 'total_unknown': False}
        if path == '/timeline/buckets':
            return httpx.Response(
                200,
                json={
                    'buckets': [{'key': '2020-01', 'count': len(self.visible())}],
                    'undated_count': 0,
                },
            )
        if path == '/timeline/photos':
            tiles = [
                r for i, r in self.visible().items() if r['in_timeline'] and i not in self.collapsed
            ]
            return httpx.Response(200, json={**page, 'bucket': params['bucket'], 'photos': tiles})
        if path == '/albums':
            return httpx.Response(
                200,
                json={
                    **page,
                    'albums': [
                        {
                            'album_id': a,
                            'kind': 'manual',
                            'title': a,
                            'sort': 'position',
                            'member_count': len(self.members[a]),
                        }
                        for a in self.albums
                    ],
                },
            )
        if m := re.fullmatch(r'/albums/(.+)/photos', path):
            ids = [i for i in self.members[m.group(1)] if i not in self.hidden]
            return httpx.Response(
                200, json={**page, 'bucket': '', 'photos': [self.photos[i] for i in ids]}
            )
        return httpx.Response(404)
