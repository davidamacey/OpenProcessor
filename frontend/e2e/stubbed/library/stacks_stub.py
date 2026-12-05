"""Stub data for the stack and culling screens: fictional stacks of near copies drawn as
coloured pictures (no real photo is used), the stack, culling and settings routes of
`contracts/ts/libraryWire.ts` (`src/schemas/curation/library_curate.py`) with the state they
change, and the duplicate run the stacks come from.

`serve_stacks(stub)` serves the library shell (`stub_data.serve_library`), the Photos timeline
with stack sizes on its tiles, and the routes; it returns the `StacksData` a test reads to know
what is on screen and what was written. A test overrides a route with a later `stub.on(...)`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


# The shared library stub sits beside this file; the audit loads this module as `library.stacks_stub`.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.contract import fill, job
from stub_data import LIBRARY_PREFIX, buckets, photos_page, serve_library, tile


REASONS = (
    'Sharper faces',
    'Fewer clipped pixels',
    'Eyes open on every face',
    'Larger face',
    'Sharper picture',
)
HUES = (205, 28, 140, 330, 50, 265, 175, 10)
PROFILE_SCHEMA = {
    'type': 'object',
    'properties': {
        'thresholds': {
            'type': 'object',
            'properties': {
                'blur_max': {
                    'type': 'number',
                    'minimum': 0,
                    'maximum': 1,
                    'description': 'Photos blurrier than this are suggested as rejects.',
                },
                'duplicate_of_top': {
                    'type': 'boolean',
                    'description': 'Suggest rejecting a near copy of the top photo of its stack.',
                },
            },
        },
        'weights': {
            'type': 'object',
            'properties': {
                'face_sharpness': {
                    'type': 'number',
                    'minimum': 0,
                    'description': 'How much sharp faces count towards the top photo.',
                },
                'exposure': {'type': 'number', 'minimum': 0},
            },
        },
    },
}


def photo_svg(image_id: str) -> str:
    """A drawn picture: a soft two-colour gradient and a sun, the same for the same id."""
    n = sum(ord(c) for c in image_id)
    hue = HUES[n % len(HUES)]
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 90" width="480" height="360">'
        '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="hsl({hue} 55% 78%)"/>'
        f'<stop offset="1" stop-color="hsl({(hue + 40) % 360} 50% 52%)"/></linearGradient></defs>'
        '<rect width="120" height="90" fill="url(#g)"/>'
        f'<circle cx="{30 + n % 60}" cy="{24 + n % 20}" r="9" fill="hsl({hue} 80% 92%)"/>'
        '<path d="M0 90 L0 66 Q30 48 58 66 T120 62 L120 90 Z" fill="rgba(20,30,40,0.35)"/>'
        '</svg>'
    )


def image_ids(group: int, size: int) -> list[str]:
    return [f'st{group:02d}-{i}' for i in range(size)]


@dataclass
class StackRow:
    group_id: str
    members: list[str]
    top: str
    top_source: str = 'auto'
    revision: int = 1
    # The wire's `StackReason` and the words the server serves for it.
    reason: str = 'near_copy'
    reason_label: str = 'Near copies'


@dataclass
class StacksData:
    """What `serve_stacks` serves and what the screens changed."""

    stacks: dict[str, StackRow]
    profile: dict[str, Any]
    settings: dict[str, Any]
    suggestions: list[dict[str, Any]]
    ops: dict[str, StackRow] = field(default_factory=dict)
    undone: list[str] = field(default_factory=list)
    runs: int = 0
    next_op: int = 1
    applied: list[dict[str, Any]] = field(default_factory=list)

    def first(self) -> StackRow:
        return next(iter(self.stacks.values()))


def group_id(i: int) -> str:
    return f'2c8f4b06-7a1e-4d52-9f0a-6a1d0b7c{i:04d}'


def make_stacks(n_stacks: int, base_size: int) -> dict[str, StackRow]:
    out: dict[str, StackRow] = {}
    for i in range(n_stacks):
        ids = image_ids(i, base_size + i % 4)
        out[group_id(i)] = StackRow(group_id(i), ids, ids[0])
    return out


def member_tile(image_id: str, size: int) -> dict[str, Any]:
    base = tile('2024-06', sum(ord(c) for c in image_id) % 40, 'June 2024')
    return {
        **base,
        'image_id': image_id,
        'thumbnail_url': f'{LIBRARY_PREFIX}/library/photos/{image_id}/thumbnail',
        'badges': ['stack'],
        'alt': f'Photo {image_id} of a stack',
        'stack_size': size,
    }


def member(row: StackRow, image_id: str) -> dict[str, Any]:
    rank = 1 + sorted(row.members, key=lambda m: m != row.top).index(image_id)
    return {
        **member_tile(image_id, len(row.members)),
        'rank': rank,
        'score': round(0.9 - 0.11 * (rank - 1), 2),
        'contributions': {'face_sharpness': 0.4, 'exposure': 0.1},
        'reasons': [] if rank == 1 else list(REASONS[: 1 + rank % 3]),
    }


def full(row: StackRow) -> dict[str, Any]:
    order = sorted(row.members, key=lambda m: (m != row.top, m))
    return {
        'group_id': row.group_id,
        'members': [member(row, m) for m in order],
        'top_image_id': row.top,
        'top_source': row.top_source,
        'reason': row.reason,
        'reason_label': row.reason_label,
        'revision': row.revision,
    }


def summary(row: StackRow) -> dict[str, Any]:
    return {
        'group_id': row.group_id,
        'size': len(row.members),
        'top': member_tile(row.top, len(row.members)),
        'top_source': row.top_source,
        'reason': row.reason,
        'reason_label': row.reason_label,
    }


def make_suggestions(n: int, rejects_first: int = 0) -> list[dict[str, Any]]:
    """`n` suggestions, a pick for every third; the first `rejects_first` are all rejects."""
    out = []
    for i in range(n):
        reject = i % 3 != 0 or i < rejects_first
        out.append(
            {
                **tile('2024-05', i, 'May 2024'),
                'image_id': f'cull-{i:03d}',
                'thumbnail_url': f'{LIBRARY_PREFIX}/library/photos/cull-{i:03d}/thumbnail',
                'alt': f'Photo cull-{i:03d}',
                'suggest': 'reject' if reject else 'pick',
                'reasons': [
                    {
                        'label': 'Blurry',
                        'text': 'Blurry: it is less sharp than your culling limit allows',
                        'value': 0.12 + i / 200,
                        'threshold': 0.3,
                    }
                    if reject
                    else {
                        'label': 'Sharpest of its stack',
                        'text': 'Sharpest of its stack',
                        'value': None,
                        'threshold': None,
                    }
                ],
            }
        )
    return out


def counts_of(items: list[dict[str, Any]], capped: bool = False) -> dict[str, Any]:
    """The counts of one served page; `capped` when more pages follow it."""
    pick = sum(1 for s in items if s['suggest'] == 'pick')
    reject = sum(1 for s in items if s['suggest'] == 'reject')
    return {
        'pick': pick,
        'reject': reject,
        'none': 9000,
        'pick_capped': capped and pick > 0,
        'reject_capped': capped and reject > 0,
    }


def page(items: list[dict[str, Any]], query: dict[str, list[str]], key: str) -> dict[str, Any]:
    start = int(query.get('cursor', ['0'])[0])
    limit = int(query.get('limit', ['100'])[0])
    end = min(len(items), start + limit)
    return {
        'next_cursor': str(end) if end < len(items) else None,
        'total': len(items),
        'total_capped': False,
        'total_unknown': False,
        key: items[start:end],
    }


def _query(request: Any) -> dict[str, list[str]]:
    return parse_qs(urlparse(request.url).query)


def serve_stacks(
    stub: Any,
    n_stacks: int = 12,
    base_size: int = 3,
    n_suggestions: int = 9,
    rejects_first: int = 0,
    hide_low_quality: bool = False,
) -> StacksData:
    """Serve a library with stacks: the shell and the Photos timeline (stacked tiles carry their
    size), the stack and culling routes, the library settings, every write and its undo, and
    the duplicate run that makes the stacks again."""
    lib = serve_library(stub, total=240, n_months=6)
    suggestions = make_suggestions(n_suggestions, rejects_first)
    data = StacksData(
        make_stacks(n_stacks, base_size),
        {
            'thresholds': {'blur_max': 0.3, 'duplicate_of_top': True},
            'weights': {'face_sharpness': 0.4, 'exposure': 0.2},
            'revision': 2,
            'json_schema': PROFILE_SCHEMA,
        },
        {'hide_low_quality': hide_low_quality, 'revision': 4},
        suggestions,
    )

    def thumbnail(_request: Any, match: Any) -> Any:
        return (200, photo_svg(match.group(1)), 'image/svg+xml')

    stub.on('GET', r'/library/photos/([^/?]+)/thumbnail', thumbnail)

    def timeline_photos(request: Any, _match: Any) -> Any:
        q = _query(request)
        lib.photo_requests.append(q)
        served = photos_page(lib, q)
        for i, photo in enumerate(served['photos']):
            if i % 5 == 0:
                photo['stack_size'] = 2 + i % 4
                photo['badges'] = [*photo['badges'], 'stack']
        return served

    stub.on('GET', r'/library/timeline/photos$', timeline_photos)
    stub.on('GET', r'/library/timeline/buckets$', lambda r, m: buckets(lib))

    def listing(request: Any, _match: Any) -> Any:
        return page([summary(r) for r in data.stacks.values()], _query(request), 'stacks')

    stub.on('GET', r'/library/stacks(\?|$)', listing)

    def one(_request: Any, match: Any) -> Any:
        row = data.stacks.get(match.group(1))
        if row is None:
            return (404, {'detail': 'This stack was not found. It may have been broken apart.'})
        return full(row)

    stub.on('GET', r'/library/stacks/([0-9a-f-]+)$', one)

    def set_top(request: Any, match: Any) -> Any:
        row = data.stacks[match.group(1)]
        body = request.post_data_json
        if body['expected_revision'] != row.revision:
            return (409, {'detail': 'This stack was changed since you opened it.'})
        row.top, row.top_source = body['image_id'], 'human'
        row.revision += 1
        return full(row)

    stub.on('POST', r'/library/stacks/([0-9a-f-]+)/top$', set_top)

    def op(kind: str, row: StackRow, n: int, dry: bool = False) -> dict[str, Any]:
        op_id = None if dry else f'op-stack-{data.next_op}'
        if op_id:
            data.next_op += 1
            data.ops[op_id] = row
        return {'dry_run': dry, 'n_photos': n, 'changes': {}, 'op_id': op_id, 'job_id': None}

    def keep_top(request: Any, match: Any) -> Any:
        row = data.stacks[match.group(1)]
        dry = request.post_data_json['dry_run']
        res = op('keep', row, len(row.members) - 1, dry)
        if not dry:
            del data.stacks[row.group_id]
        return res

    stub.on('POST', r'/library/stacks/([0-9a-f-]+)/keep_top$', keep_top)

    def unstack(_request: Any, match: Any) -> Any:
        row = data.stacks.pop(match.group(1))
        return op('break', row, len(row.members))

    stub.on('DELETE', r'/library/stacks/([0-9a-f-]+)$', unstack)

    def undo(_request: Any, match: Any) -> Any:
        data.undone.append(match.group(1))
        row = data.ops.get(match.group(1))
        if row is not None:
            data.stacks[row.group_id] = row
        return {'dry_run': False, 'n_media': 0, 'samples': [], 'op_id': None, 'job_id': None}

    stub.on('POST', r'/library/operations/(op-[a-z]+-[0-9]+)/undo$', undo)

    stub.on('GET', r'/library/culling/profile$', lambda r, m: data.profile)

    def put_profile(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        if body['expected_revision'] != data.profile['revision']:
            return (409, {'detail': 'The culling settings were changed since you opened them.'})
        data.profile = {
            **data.profile,
            'thresholds': body['thresholds'],
            'weights': body['weights'],
            'revision': data.profile['revision'] + 1,
        }
        return data.profile

    stub.on('PUT', r'/library/culling/profile$', put_profile)

    def culling(request: Any, _match: Any) -> Any:
        served = page(data.suggestions, _query(request), 'photos')
        return {
            **served,
            'counts': counts_of(served['photos'], capped=served['next_cursor'] is not None),
        }

    stub.on('GET', r'/library/culling/suggestions(\?|$)', culling)

    def apply(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        want = {'both': ('pick', 'reject'), 'pick': ('pick',), 'reject': ('reject',)}[
            body['accept']
        ]
        n = sum(1 for s in data.suggestions if s['suggest'] in want)
        if body['dry_run']:
            return {'dry_run': True, 'n_photos': n, 'changes': {}, 'op_id': None, 'job_id': None}
        data.applied.append(body)
        op_id = f'op-cull-{data.next_op}'
        data.next_op += 1
        return {'dry_run': False, 'n_photos': n, 'changes': {}, 'op_id': op_id, 'job_id': None}

    stub.on('POST', r'/library/culling/apply$', apply)

    def settings_full() -> dict[str, Any]:
        return {
            'language': 'en',
            'language_options': ['en'],
            'home_place': None,
            'home_inferred': None,
            'home_inferred_since': None,
            'holiday_country': None,
            'holiday_subdivision': None,
            'memories_enabled': False,
            'vlm_titles': 'off',
            'questions': 'off',
            'search_languages': ['es', 'fr', 'de', 'pt', 'zh'],
            'search_language_options': ['de', 'es', 'fr', 'pt', 'zh'],
            'search_translation': 'local',
            'lookup_available': False,
            'calendar_store_descriptions': False,
            'body_link': False,
            **data.settings,
        }

    stub.on('GET', r'/library/settings$', lambda r, m: settings_full())

    def patch_settings(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        if body['expected_revision'] != data.settings['revision']:
            return (409, {'detail': 'Your library settings were changed since you opened them.'})
        data.settings = {
            'hide_low_quality': body['hide_low_quality'],
            'revision': data.settings['revision'] + 1,
        }
        return settings_full()

    stub.on('PATCH', r'/library/settings$', patch_settings)

    serve_run(stub, data)
    return data


def serve_run(stub: Any, data: StacksData) -> None:
    """The duplicate run "Find near copies again" starts: one job that has finished by the time it
    is read, and the status the run reloads."""

    def start(_request: Any, _match: Any) -> Any:
        data.runs += 1
        return (202, {'job_id': f'job-near-{data.runs}', 'kind': 'near_dup_run'})

    stub.on('POST', r'/near_duplicates/runs$', start)
    stub.on(
        'GET',
        r'/jobs/job-near-[0-9]+$',
        lambda r, m: job(m.group(0).split('/')[-1], 'completed', kind='near_dup_run'),
    )
    stub.on('GET', r'/near_duplicates/status$', lambda r, m: fill('NearDupStatus'))

    def detail(_request: Any, match: Any) -> Any:
        row = data.stacks.get(match.group(1))
        if row is None:
            return (404, {'detail': 'This group was not found.'})
        members = [
            fill(
                'NearDupMemberView',
                member_id=m,
                is_representative=i == 0,
                cosine_to_rep=1.0 - i * 0.004,
                thumbnail_url=f'{LIBRARY_PREFIX}/library/photos/{m}/thumbnail',
                image_id=m,
                crop_id=None,
                class_name=None,
                in_holdout=False,
                decision=None,
            )
            for i, m in enumerate(row.members)
        ]
        group = fill(
            'NearDupGroupSummary',
            group_id=row.group_id,
            purpose='dedup',
            size=len(members),
            representative_id=row.members[0],
            min_edge_cosine=0.99,
            min_cosine_to_rep=0.98,
            has_holdout=False,
            representative_thumbnail_url=f'{LIBRARY_PREFIX}/library/photos/{row.members[0]}/thumbnail',
        )
        return fill('NearDupGroupDetail', group=group, members=members)

    stub.on('GET', r'/near_duplicates/groups/([0-9a-f-]+)$', detail)
