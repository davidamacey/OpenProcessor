"""Stub data for the collection and utility screens (albums, smart albums, keywords, Recently
added, Duplicates, Hidden, Archived, Trash), shaped like the wire models' examples
(`contracts/ts/libraryWire.ts`). `serve_collections(stub)` serves a library project, the
timeline reads of `stub_data.serve_library` (every filtered list answers the same photos) and
the collection routes; it returns a `Collections` the test reads and changes: the lists served
and every write the screens made.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlparse

from fixtures.contract import fill
from fixtures.wire import library_model
from stub_data import (
    LIBRARY_PREFIX,
    Library,
    buckets,
    months,
    photos_page,
    serve_library,
    serve_writes,
    tile,
)


def page_of(**rows: Any) -> dict[str, Any]:
    """A `CountedPage` answer of the one list given."""
    (items,) = rows.values()
    return {
        'next_cursor': None,
        'total': len(items),
        'total_capped': False,
        'total_unknown': False,
        **rows,
    }


def album(album_id: str, title: str, count: int, **over: Any) -> dict[str, Any]:
    return {
        'album_id': album_id,
        'kind': 'manual',
        'title': title,
        'description': None,
        'cover_url': None,
        'sort': 'position',
        'member_count': count,
        'revision': 1,
        **over,
    }


def keyword(key: str, name: str, parent: str | None, path: str, count: int) -> dict[str, Any]:
    return {
        'keyword_id': key,
        'name': name,
        'parent_id': parent,
        'path': path,
        'count': count,
        'source': 'user',
    }


def smart_album(sid: str, title: str, count: int, **over: Any) -> dict[str, Any]:
    return {
        'smart_album_id': sid,
        'title': title,
        'kind': 'smart_album',
        'rule': {
            'match': 'all',
            'rules': [
                {'field': 'favourite', 'op': 'is', 'value': True},
                {'field': 'taken_at', 'op': 'between', 'value': ['2019-06-01', '2019-08-31']},
            ],
        },
        'pinned': False,
        'count': count,
        'count_capped': False,
        'count_unknown': False,
        'cover_url': None,
        'revision': 1,
        **over,
    }


def trash_tile(i: int, days_left: int) -> dict[str, Any]:
    return {
        **tile('2024-06', i, 'June 2024'),
        'trashed_at': '2026-11-01T10:00:00',
        'days_left': days_left,
    }


def trash_track(i: int, days_left: int) -> dict[str, Any]:
    return {
        'track_id': f'trk-{i + 1}',
        'file_name': f'walk-{i + 1}.gpx',
        'start_utc': '2019-06-14T08:00:00Z',
        'n_points': 120 + i * 40,
        'trashed_at': '2026-11-01T10:00:00',
        'days_left': days_left,
    }


FAVOURITES_ID = 'a-favourites'
PORTUGAL_ID = 'a-portugal'
RULE_FIELDS = [
    {
        'field': 'favourite',
        'label': 'Favorite',
        'value_kind': 'bool',
        'operators': ['is'],
        'value_source_url': None,
    },
    {
        'field': 'taken_at',
        'label': 'Date taken',
        'value_kind': 'date_range',
        'operators': ['between'],
        'value_source_url': None,
    },
    {
        'field': 'class_name',
        'label': 'Objects',
        'value_kind': 'string_list',
        'operators': ['contains_any', 'contains_all', 'contains_none'],
        'value_source_url': f'{LIBRARY_PREFIX}/library/facets?fields=class_name',
    },
    {
        'field': 'keyword',
        'label': 'Keyword',
        'value_kind': 'string_list',
        'operators': ['contains_any'],
        'value_source_url': None,
    },
    {
        'field': 'text',
        'label': 'Text in the photo',
        'value_kind': 'string',
        'operators': ['contains'],
        'value_source_url': None,
    },
]
KEPT = {
    'n_photos': 5,
    'projects': [{'project': 'cars', 'n_photos': 3}, {'project': 'vans', 'n_photos': 2}],
    'sentence': '5 photos stay as training data of the models of cars and vans.',
}


@dataclass
class Collections:
    lib: Library
    albums: list[dict[str, Any]] = field(default_factory=list)
    smart_albums: list[dict[str, Any]] = field(default_factory=list)
    keywords: list[dict[str, Any]] = field(default_factory=list)
    trash: list[dict[str, Any]] = field(default_factory=list)
    trash_tracks: list[dict[str, Any]] = field(default_factory=list)
    kept: dict[str, Any] = field(default_factory=lambda: {**KEPT})
    max_conditions: int = 50
    previews: list[dict[str, Any]] = field(default_factory=list)
    # The photos of an album in its own order, as `albums/{id}/photos` serves them.
    ordered: list[dict[str, Any]] = field(
        default_factory=lambda: [tile('2019-06', i, 'June 2019') for i in range(12)]
    )
    writes: list[tuple[str, str, Any]] = field(default_factory=list)


def default_collections(lib: Library) -> Collections:
    return Collections(
        lib=lib,
        albums=[
            album(FAVOURITES_ID, 'Favorites', lib.total // 9, kind='favourites', sort='taken_desc'),
            album(
                PORTUGAL_ID,
                'Portugal 2019',
                120,
                sort='taken_desc',
                description='Two weeks in June',
            ),
            album('a-family', 'Family', 48, sort='taken_desc'),
            album('a-empty', 'Road trip', 0),
        ],
        smart_albums=[
            smart_album('s-summer', 'Summer favorites', 52),
            smart_album('s-cars', 'Cars in Lisbon', 10_000, count_capped=True, kind='saved_search'),
        ],
        keywords=[
            keyword('k-travel', 'Travel', None, 'Travel', 340),
            keyword('k-portugal', 'Portugal', 'k-travel', 'Travel/Portugal', 212),
            keyword('k-lisbon', 'Lisbon', 'k-portugal', 'Travel/Portugal/Lisbon', 90),
            keyword('k-animals', 'Animals', None, 'Animals', 20),
            keyword('k-birthday', 'Birthday', None, 'Birthday', 15),
        ],
        trash=[trash_tile(i, 30 - i * 3) for i in range(8)],
        trash_tracks=[trash_track(i, 20 - i * 6) for i in range(2)],
    )


def _find(rows: list[dict[str, Any]], key: str, value: str) -> dict[str, Any]:
    return next(r for r in rows if r[key] == value)


def _id(match: Any) -> str:
    return match.group(1)


CAP = 10_000  # the most a count is served exactly; past it the answer says `total_capped`


def serve_media_trash(stub: Any, c: Collections | None = None) -> None:
    """`POST {L}/tracks/trash|restore`: move the ids as one operation. With a `Collections` the
    trash lists follow the write; a track that came from a video answers 422 `embedded_track`. A
    video goes through the photo trash."""
    ops = iter(range(1, 10_000))

    def move(request: Any, match: Any) -> Any:
        action = match.group(1)
        ids_ = request.post_data_json['ids']
        if c is not None:
            if action == 'restore':
                c.trash_tracks[:] = [r for r in c.trash_tracks if r['track_id'] not in ids_]
            c.writes.append((action.upper(), 'tracks', ids_))
        return {'n_changed': len(ids_), 'dry_run': False, 'op_id': f'op-media-{next(ops)}'}

    stub.on('POST', r'/library/tracks/(trash|restore)$', move)


def serve_collections(
    stub: Any, total: int = 1204, n_months: int = 24, *, capped: bool = False
) -> Collections:
    """Serve a library project and every collection route; returns what is served. With `capped`
    every list's total is the cap and says so, as a long list is served."""
    lib = serve_library(stub, total=total, n_months=n_months)
    serve_writes(stub, lib)
    c = default_collections(lib)
    if capped:
        for row in c.smart_albums:
            row.update(count=CAP, count_capped=True)
    ids = iter(range(1, 10_000))

    def narrowed(request: Any) -> tuple[Library, dict[str, list[str]]]:
        """The photos a filtered list holds: the member count of its album, smart album or
        keyword, so a screen's title and its photos agree."""
        query = parse_qs(urlparse(request.url).query)
        count = lib.total
        if not lib.total:
            return lib, query
        if 'album' in query:
            count = _find(c.albums, 'album_id', query['album'][0])['member_count']
        elif 'smart_album' in query:
            count = _find(c.smart_albums, 'smart_album_id', query['smart_album'][0])['count']
        elif 'keyword' in query:
            count = _find(c.keywords, 'path', query['keyword'][0])['count']
        elif query.get('visibility') in (['hidden'], ['archived']) and not capped:
            # With `capped` these lists are long too (the state a list past the cap shows).
            count = 14 if query['visibility'] == ['hidden'] else 37
        elif 'favourite' in query:
            count = lib.total // 9
        if count == lib.total:
            return lib, query
        return Library(
            months(count, min(len(lib.months), max(1, count // 20))) if count else []
        ), query

    def timeline_buckets(request: Any, _m: Any) -> Any:
        sub, _ = narrowed(request)
        return buckets(sub)

    def timeline_photos(request: Any, _m: Any) -> Any:
        sub, query = narrowed(request)
        lib.photo_requests.append(query)
        page = photos_page(sub, query)
        return {**page, 'total': CAP, 'total_capped': True} if capped else page

    stub.on('GET', r'/library/timeline/buckets$', timeline_buckets)
    stub.on('GET', r'/library/timeline/photos$', timeline_photos)

    def write(method: str, path: str, body: Any = None) -> None:
        c.writes.append((method, path, body))

    # Albums
    stub.on('GET', r'/library/albums$', lambda _r, _m: page_of(albums=c.albums))
    stub.on('GET', r'/library/albums/([^/]+)$', lambda _r, m: _find(c.albums, 'album_id', _id(m)))

    def create_album(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        made = album(
            f'a-new-{next(ids)}',
            body['title'],
            0,
            description=body.get('description'),
            sort=body['sort'],
        )
        c.albums.append(made)
        write('POST', 'albums', body)
        return 201, made

    def patch_album(request: Any, m: Any) -> Any:
        body = request.post_data_json
        row = _find(c.albums, 'album_id', _id(m))
        row.update(
            {
                k: v
                for k, v in body.items()
                if k in ('title', 'description', 'sort') and v is not None
            }
        )
        row['revision'] += 1
        write('PATCH', _id(m), body)
        return row

    def delete_album(_request: Any, m: Any) -> Any:
        c.albums[:] = [a for a in c.albums if a['album_id'] != _id(m)]
        write('DELETE', _id(m))
        return {}

    stub.on('POST', r'/library/albums$', create_album)
    stub.on('PATCH', r'/library/albums/([^/]+)$', patch_album)
    stub.on('DELETE', r'/library/albums/([^/]+)$', delete_album)
    stub.on(
        'POST',
        r'/library/albums/([^/]+)/photos/remove$',
        lambda request, m: (
            write('REMOVE', _id(m), request.post_data_json)
            or {
                'dry_run': False,
                'n_photos': len(request.post_data_json['selection'].get('image_ids') or [1]),
                'changes': {},
                'op_id': f'op-rm-{next(ids)}',
                'job_id': None,
            }
        ),
    )

    def add_photos(request: Any, m: Any) -> Any:
        body = request.post_data_json
        row = _find(c.albums, 'album_id', _id(m))
        picked = body['selection']
        n = len(picked.get('image_ids') or []) or lib.months[0].count
        row['member_count'] += n
        write('ADD', _id(m), body)
        return {
            'dry_run': False,
            'n_photos': n,
            'changes': {},
            'op_id': f'op-add-{next(ids)}',
            'job_id': None,
        }

    stub.on('POST', r'/library/albums/([^/]+)/photos$', add_photos)

    def reorder(request: Any, m: Any) -> Any:
        body = request.post_data_json
        row = _find(c.albums, 'album_id', _id(m))
        moved = [p for p in c.ordered if p['image_id'] in body['image_ids']]
        rest = [p for p in c.ordered if p not in moved]
        anchor = body['after_image_id']
        at = 0 if anchor is None else [p['image_id'] for p in rest].index(anchor) + 1
        c.ordered = rest[:at] + moved + rest[at:]
        row['revision'] += 1
        write('REORDER', _id(m), body)
        return row

    def ordered_photos(_request: Any, m: Any) -> Any:
        held = c.ordered if _find(c.albums, 'album_id', _id(m))['member_count'] else []
        return {**page_of(photos=held), 'bucket': ''}

    stub.on('GET', r'/library/albums/([^/]+)/photos$', ordered_photos)
    stub.on('POST', r'/library/albums/([^/]+)/photos/reorder$', reorder)

    # Smart albums and their rules
    stub.on(
        'GET',
        r'/library/smart_albums$',
        lambda _r, _m: page_of(smart_albums=c.smart_albums),
    )
    stub.on(
        'GET',
        r'/library/smart_albums/([^/]+)$',
        lambda _r, m: _find(c.smart_albums, 'smart_album_id', _id(m)),
    )
    stub.on(
        'GET',
        r'/library/rules/schema$',
        lambda _r, _m: {
            'version': 'library_rule/1',
            'fields': RULE_FIELDS,
            'max_depth': 3,
            'max_conditions': c.max_conditions,
        },
    )
    # The new-album editor offers the served presets.
    stub.on('GET', r'/library/rules/presets$', library_model('RulePresets'))
    stub.on(
        'GET',
        r'/library/facets$',
        lambda _r, _m: {
            'fields': {
                'class_name': [
                    {'value': name, 'label': name, 'count': n}
                    for name, n in (('car', 340), ('van', 80), ('bicycle', 12))
                ]
            }
        },
    )

    def preview(request: Any, _m: Any) -> Any:
        c.previews.append(request.post_data_json)
        return {
            'count': 52,
            'count_capped': False,
            'count_unknown': False,
            'photos': [tile('2019-06', i, 'June 2019') for i in range(6)],
        }

    def save_smart(request: Any, m: Any = None) -> Any:
        body = request.post_data_json
        if m is None:
            made = smart_album(
                f's-new-{next(ids)}',
                body['title'],
                52,
                **{k: body[k] for k in ('kind', 'rule', 'pinned')},
            )
            c.smart_albums.append(made)
            write('POST', 'smart_albums', body)
            return 201, made
        row = _find(c.smart_albums, 'smart_album_id', _id(m))
        row.update({k: body[k] for k in ('title', 'kind', 'rule', 'pinned')})
        row['revision'] += 1
        write('PUT', _id(m), body)
        return row

    def delete_smart(_request: Any, m: Any) -> Any:
        c.smart_albums[:] = [s for s in c.smart_albums if s['smart_album_id'] != _id(m)]
        write('DELETE', _id(m))
        return {}

    stub.on('POST', r'/library/smart_albums/preview$', preview)
    stub.on('POST', r'/library/smart_albums$', lambda r, _m: save_smart(r))
    stub.on('PUT', r'/library/smart_albums/([^/]+)$', save_smart)
    stub.on('DELETE', r'/library/smart_albums/([^/]+)$', delete_smart)

    # Keywords
    stub.on('GET', r'/library/keywords$', lambda _r, _m: page_of(keywords=c.keywords))

    def create_keyword(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        parent = next((k for k in c.keywords if k['keyword_id'] == body['parent_id']), None)
        path = f'{parent["path"]}/{body["name"]}' if parent else body['name']
        made = keyword(f'k-new-{next(ids)}', body['name'], body['parent_id'], path, 0)
        c.keywords.append(made)
        write('POST', 'keywords', body)
        return 201, made

    def patch_keyword(request: Any, m: Any) -> Any:
        body = request.post_data_json
        row = _find(c.keywords, 'keyword_id', _id(m))
        row['name'] = body['name']
        write('PATCH', _id(m), body)
        return row

    def delete_keyword(_request: Any, m: Any) -> Any:
        if any(k['parent_id'] == _id(m) for k in c.keywords):
            return 409, {
                'detail': {
                    'error': 'keyword_has_children',
                    'message': 'This keyword has keywords inside it. Delete or move those first.',
                }
            }
        c.keywords[:] = [k for k in c.keywords if k['keyword_id'] != _id(m)]
        write('DELETE', _id(m))
        return {}

    stub.on('POST', r'/library/keywords$', create_keyword)
    stub.on('PATCH', r'/library/keywords/([^/]+)$', patch_keyword)
    stub.on('DELETE', r'/library/keywords/([^/]+)$', delete_keyword)

    # Trash: the asked kind's list is filled, the other is empty; the page counts every kind.
    def trash_page(request: Any, _m: Any) -> dict[str, Any]:
        kind = parse_qs(urlparse(request.url).query).get('kind', ['photo'])[0]
        rows = {'photo': c.trash, 'track': c.trash_tracks}[kind]
        return {
            **page_of(photos=c.trash if kind == 'photo' else []),
            'total': len(rows),
            'tracks': c.trash_tracks if kind == 'track' else [],
            'n_tracks': len(c.trash_tracks),
            **({'total': CAP, 'total_capped': True} if capped and kind == 'photo' else {}),
            'retention_days': 30,
        }

    stub.on('GET', r'/library/trash$', trash_page)
    serve_media_trash(stub, c)

    def restore(request: Any, _m: Any) -> Any:
        ids_ = request.post_data_json['selection']['image_ids']
        c.trash[:] = [t for t in c.trash if t['image_id'] not in ids_]
        write('RESTORE', 'photos', ids_)
        return {
            'dry_run': False,
            'n_photos': len(ids_),
            'changes': {},
            'op_id': f'op-restore-{next(ids)}',
            'job_id': None,
        }

    def empty(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        # A video waits among the photos; the served counts keep it apart from `n_photos`.
        stills = [t for t in c.trash if t.get('media_kind') != 'video']
        counts = {
            'dry_run': body['dry_run'],
            'n_photos': len(stills),
            'n_videos': len(c.trash) - len(stills),
            'n_tracks': len(c.trash_tracks),
            'n_track_points': len(c.trash_tracks) * 10,
            'n_items': len(stills) * 2,
            'n_faces': len(stills),
            'kept_for_models': c.kept,
            'job_id': None if body['dry_run'] else f'job-{next(ids)}',
        }
        if not body['dry_run']:
            write('EMPTY', 'trash', body)
            c.trash.clear()
            c.trash_tracks.clear()
        return counts

    stub.on('POST', r'/library/photos/restore$', restore)
    stub.on('POST', r'/library/trash/empty$', empty)
    return c


# Duplicates: the near-duplicate routes the Duplicates screen reads.
DUP_GROUPS = [
    fill(
        'NearDupGroupSummary',
        group_id=f'11111111-1111-1111-1111-11111111111{i}',
        purpose='dedup',
        size=size,
        representative_id='img-a',
        min_edge_cosine=0.99,
        min_cosine_to_rep=0.98,
        has_holdout=False,
        representative_thumbnail_url=f'{LIBRARY_PREFIX}/library/photos/dup-{i}/thumbnail',
    )
    for i, size in enumerate((4, 3, 2))
]


DUP_IMAGES = ('img-a', 'img-b', 'img-c')
DUP_SIMILARITY = {
    1: fill('NearDupSimilarity', band='nearly_identical', words='Nearly identical', percent=99),
    2: fill('NearDupSimilarity', band='very_similar', words='Very similar', percent=96),
}
DUP_PHOTOS = {
    'img-a': fill(
        'NearDupPhotoFacts',
        file_name='IMG_0042.JPG',
        file_format='JPEG',
        width=4032,
        height=3024,
        size_bytes=4_200_000,
        taken_local='2024-06-14T18:22:05',
        edited=False,
    ),
    'img-b': fill(
        'NearDupPhotoFacts',
        file_name='IMG_0042 copy.JPG',
        file_format='JPEG',
        width=2016,
        height=1512,
        size_bytes=900_000,
        taken_local='2024-06-14T18:22:05',
        edited=True,
    ),
    'img-c': fill(
        'NearDupPhotoFacts',
        file_name='IMG_0042.HEIC',
        file_format='HEIC',
        width=4032,
        height=3024,
        size_bytes=2_100_000,
        taken_local='2024-06-14T18:22:05',
        edited=False,
    ),
}


def serve_duplicates(stub: Any, groups: list[dict[str, Any]] | None = None) -> None:
    """Serve a library project and the exact-duplicate groups (none for `[]`)."""
    serve_library(stub)
    served = DUP_GROUPS if groups is None else groups

    def groups_page(request: Any, _m: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        assert query['level'] == ['image'] and query['purpose'] == ['dedup'], query
        return fill(
            'NearDupGroupPage',
            items=served,
            next_cursor=None,
            empty_reason=None if served else 'No two photos are the same picture.',
        )

    def detail(_request: Any, m: Any) -> Any:
        group = served[0]
        return fill(
            'NearDupGroupDetail',
            group=group,
            members=[
                fill(
                    'NearDupMemberView',
                    member_id=img,
                    is_representative=i == 0,
                    cosine_to_rep=1.0 - i * 0.004,
                    similarity=None if i == 0 else DUP_SIMILARITY[i],
                    photo=DUP_PHOTOS[img],
                    thumbnail_url=f'{LIBRARY_PREFIX}/library/photos/{img}/thumbnail',
                    image_id=img,
                    crop_id=None,
                    class_name=None,
                    in_holdout=False,
                    decision=None,
                )
                for i, img in enumerate(DUP_IMAGES)
            ],
        )

    def stack(_request: Any, _m: Any) -> Any:
        return fill(
            'Stack',
            group_id=served[0]['group_id'],
            members=[
                fill(
                    'StackMember',
                    **{
                        **tile('2024-06', i, 'June 2024'),
                        'image_id': img,
                        'thumbnail_url': f'{LIBRARY_PREFIX}/library/photos/{img}/thumbnail',
                        'rank': i + 1,
                        'reasons': ['Sharper faces', 'Fewer clipped pixels'] if i == 0 else [],
                    },
                )
                for i, img in enumerate(DUP_IMAGES)
            ],
            top_image_id=DUP_IMAGES[0],
            top_source='auto',
            reason='near_copy',
            reason_label='Near copies',
            revision=1,
        )

    def keep(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        dry = body['dry_run']
        return {
            'dry_run': dry,
            'n_photos': len(DUP_IMAGES) - 1,
            'changes': {},
            'op_id': None if dry else 'op-dup-keep',
            'job_id': None,
        }

    stub.on('GET', r'/near_duplicates/groups(\?|$)', groups_page)
    stub.on('GET', r'/near_duplicates/groups/[^/?]+', detail)
    stub.on('GET', r'/library/stacks/[^/?]+$', stack)
    stub.on('POST', r'/library/stacks/[^/?]+/keep_top$', keep)
    stub.on(
        'GET',
        r'/near_duplicates/decisions(\?|$)',
        fill('NearDupDecisionPage', items=[], next_cursor=None),
    )
