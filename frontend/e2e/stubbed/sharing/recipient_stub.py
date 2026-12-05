"""Stub data for the recipient's sharing screens (Shared with me, a shared album, its activity, a
partner's library), shaped like the wire models' examples (`contracts/openapi/library_models.json`,
through `library_model`). `serve_recipient(stub, ...)` serves one album shared with the signed-in
person and one partner library, with every recipient route of chapter 15 and the reads of the
person's own library for the picker; it returns a `Recipient` the test reads and changes: what is
served and every write the screens made.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'library'))

from fixtures.wire import library_model
from harness.constants import TRANSPARENT_GIF


__all__ = ['PARTNER_ID', 'SHARE_ID', 'Recipient', 'serve_recipient']

SHARE_ID = '7c1e9a40-3b52-4d68-9e07-5a2f8b1c4d30'
PARTNER_ID = 'e6a3b8d1-4c27-4590-a1f6-9b2d4e7c3a85'
ALBUM = f'/curation/shared/albums/{SHARE_ID}'
PARTNER = f'/curation/shared/partners/{PARTNER_ID}'
JOB = {
    'kind': 'share_copy',
    'kind_label': 'Copy to album',
    'id': 'job-1',
    'label': 'Copying 1 photo',
    'started_at': None,
}
COPY_STATUS = {
    'id': 'job-1',
    'status': 'completed',
    'done': 1,
    'total': 1,
    'result': {'added': 1, 'not_added': 0, 'left_out_by_rules': 0, 'cancelled': False},
    'message': '1 photo added.',
}
FLAGS = {
    'viewer': {'can_add': False, 'can_remove_any': False, 'can_edit': False, 'can_leave': False},
    'contributor': {'can_add': True, 'can_remove_any': False, 'can_edit': False, 'can_leave': True},
    'editor': {'can_add': True, 'can_remove_any': True, 'can_edit': True, 'can_leave': True},
}


def photo(base: str, n: int, **over: Any) -> dict[str, Any]:
    image = f'p{n}'
    return library_model(
        'SharedPhoto',
        **{
            'image_id': image,
            'thumbnail_url': f'{base}/photos/{image}/thumbnail',
            'preview_url': f'{base}/photos/{image}/preview',
            'full_url': f'{base}/photos/{image}/full',
            'download_url': f'{base}/photos/{image}/download',
            'taken': f'2019-0{6 if n % 2 else 5}-0{n}T10:15:00',
            'added_by': {'kind': 'user', 'name': f'Sam {n}'},
            'can_remove': False,
            **over,
        },
    )


@dataclass
class Recipient:
    album: dict[str, Any]
    photos: list[dict[str, Any]]
    partner_photos: list[dict[str, Any]]
    activity: list[dict[str, Any]] = field(default_factory=list)
    comments_enabled: bool = True
    writes: list[tuple[str, str, Any]] = field(default_factory=list)
    detail_over: dict[str, Any] = field(default_factory=dict)


def serve_recipient(
    stub: Any,
    *,
    role: str = 'contributor',
    n_photos: int = 3,
    can_remove: bool = False,
    comments_enabled: bool = True,
    album_over: dict[str, Any] | None = None,
) -> Recipient:
    r = Recipient(
        album=library_model(
            'SharedAlbum',
            **{
                'share_id': SHARE_ID,
                'title': 'Portugal 2019',
                'owner_name': 'Sam',
                'role': role,
                'photo_count': n_photos,
                'revision': 3,
                'comments_enabled': comments_enabled,
                'can_comment': True,
                'cover_url': f'{ALBUM}/photos/p1/thumbnail',
                **FLAGS[role],
                **(album_over or {}),
            },
        ),
        photos=[photo(ALBUM, i + 1, can_remove=can_remove) for i in range(n_photos)],
        partner_photos=[photo(PARTNER, i + 1, added_by=None) for i in range(3)],
        comments_enabled=comments_enabled,
    )

    def write(method: str, what: str, body: Any = None) -> None:
        r.writes.append((method, what, body))

    def page(photos: list[dict[str, Any]]) -> dict[str, Any]:
        return library_model('SharedPhotos', photos=photos, next_cursor=None, total=len(photos))

    def detail(base: str, people: bool) -> Any:
        def handler(_request: Any, m: Any) -> Any:
            wanted = next(p for p in r.photos + r.partner_photos if p['image_id'] == m.group(1))
            return library_model(
                'SharedPhotoDetail',
                **{
                    **wanted,
                    'people': [{'name': 'Mum'}] if people else [],
                    'can_comment': True,
                    **r.detail_over,
                },
            )

        return handler

    def image(_request: Any, _m: Any) -> Any:
        return 200, TRANSPARENT_GIF, 'image/gif'

    stub.on('GET', r'/shared$', lambda _r, _m: library_model('SharedWithMe', albums=[r.album]))
    stub.on(
        'GET',
        r'/shared/partners$',
        library_model(
            'SharedPartners',
            partners=[
                library_model(
                    'PartnerLibrary',
                    partner_id=PARTNER_ID,
                    title='Sam',
                    n_photos=3,
                    months=[
                        library_model('PartnerMonth', year=2019, month=6, count=2),
                        library_model('PartnerMonth', year=2019, month=5, count=1),
                    ],
                    undated=0,
                )
            ],
        ),
    )

    def edit_album(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        write('PATCH', 'album', body)
        r.album = {
            **r.album,
            'title': body['title'] or r.album['title'],
            'revision': r.album['revision'] + 1,
        }
        return r.album

    stub.on('GET', rf'/shared/albums/{SHARE_ID}$', lambda _r, _m: r.album)
    stub.on('PATCH', rf'/shared/albums/{SHARE_ID}$', edit_album)
    stub.on('GET', rf'/shared/albums/{SHARE_ID}/photos$', lambda _r, _m: page(r.photos))
    stub.on('GET', rf'/shared/albums/{SHARE_ID}/photos/([^/]+)$', detail(ALBUM, True))
    stub.on('GET', rf'/shared/albums/{SHARE_ID}/photos/[^/]+/(thumbnail|preview|full)$', image)

    def order(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        write('PUT', 'order', body)
        r.album = {**r.album, 'revision': body['expected_revision'] + 1}
        return r.album

    def remove(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        write('DELETE', 'photos', body)
        r.photos = [p for p in r.photos if p['image_id'] not in body['image_ids']]
        r.album = {**r.album, 'photo_count': len(r.photos)}
        return r.album

    stub.on('PUT', rf'/shared/albums/{SHARE_ID}/order$', order)
    stub.on('DELETE', rf'/shared/albums/{SHARE_ID}/photos$', remove)

    def copy(request: Any, _m: Any) -> Any:
        write('POST', 'copy', request.post_data_json)
        return 202, JOB

    def copy_status(_request: Any, _m: Any) -> Any:
        return COPY_STATUS

    def upload(_request: Any, _m: Any) -> Any:
        write('POST', 'upload', None)
        return {
            'status': 'success',
            'summary': {},
            'results': [
                {
                    'status': 'success',
                    'image_id': 'new',
                    'image_path': 'beach.jpg',
                    'imohash': '',
                    'n_crops': 0,
                    'n_regions': 0,
                    'error': None,
                    'error_kind': None,
                }
            ],
        }

    def leave(_request: Any, _m: Any) -> Any:
        write('DELETE', 'membership')
        return 204, '', 'text/plain'

    stub.on('POST', rf'/shared/albums/{SHARE_ID}/copy$', copy)
    stub.on('GET', rf'/shared/albums/{SHARE_ID}/copy/job-1$', copy_status)
    stub.on('POST', rf'/shared/albums/{SHARE_ID}/upload$', upload)
    stub.on('DELETE', rf'/shared/albums/{SHARE_ID}/membership$', leave)

    def activity(_request: Any, _m: Any) -> Any:
        return library_model(
            'ShareActivity',
            items=r.activity,
            next_cursor=None,
            comments_enabled=r.comments_enabled,
        )

    def post_activity(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        write('POST', 'activity', body)
        made = library_model(
            'ShareActivityItem',
            activity_id=f'a{len(r.activity) + 1}',
            kind='comment' if 'body' in body else 'like',
            author={'kind': 'user', 'name': 'Me'},
            body=body.get('body'),
            image_id=body.get('image_id'),
            can_delete=True,
        )
        r.activity.insert(0, made)
        return 201, made

    def drop_activity(_request: Any, m: Any) -> Any:
        write('DELETE', f'activity/{m.group(1)}')
        r.activity[:] = [a for a in r.activity if a['activity_id'] != m.group(1)]
        return 204, '', 'text/plain'

    stub.on('GET', rf'/shared/albums/{SHARE_ID}/activity$', activity)
    stub.on('POST', rf'/shared/albums/{SHARE_ID}/activity$', post_activity)
    stub.on('DELETE', rf'/shared/albums/{SHARE_ID}/activity/([^/]+)$', drop_activity)

    stub.on(
        'GET',
        rf'/shared/partners/{PARTNER_ID}$',
        library_model(
            'PartnerLibrary',
            partner_id=PARTNER_ID,
            title='Sam',
            owner_name='Sam',
            n_photos=3,
            months=[
                library_model('PartnerMonth', year=2019, month=6, count=2),
                library_model('PartnerMonth', year=2019, month=5, count=1),
            ],
            undated=0,
        ),
    )
    stub.on('GET', rf'/shared/partners/{PARTNER_ID}/photos$', lambda _r, _m: page(r.partner_photos))
    stub.on('GET', rf'/shared/partners/{PARTNER_ID}/photos/([^/]+)$', detail(PARTNER, False))
    stub.on('GET', rf'/shared/partners/{PARTNER_ID}/photos/[^/]+/(thumbnail|preview|full)$', image)

    # The person's own library, for the picker: two months with one photo each.
    own = [
        library_model('TimelineBucket', key='2024-06', label='June 2024', count=1),
        library_model('TimelineBucket', key='2024-05', label='May 2024', count=1),
    ]
    stub.on('GET', r'/library/timeline/buckets$', library_model('TimelineBuckets', buckets=own))

    def own_photos(request: Any, _m: Any) -> Any:
        bucket = request.url.split('bucket=')[1].split('&')[0]
        tile = library_model('PhotoTile', image_id=f'own-{bucket}', alt=f'Own photo of {bucket}')
        return library_model(
            'TimelinePhotos', bucket=bucket, photos=[tile], next_cursor=None, total=1
        )

    stub.on('GET', r'/library/timeline/photos$', own_photos)
    return r
