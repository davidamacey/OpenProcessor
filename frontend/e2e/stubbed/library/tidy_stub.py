"""Stub data for the tidy and in-and-out screens: the clean-up page and its merge, the duplicate
files and the quarantine, zip exports, the readable folder tree, imports and rules with actions.

Shapes follow `contracts/ts/libraryWire.ts` (`src/schemas/curation/library_tidy.py`); every title,
count, sentence and refusal on screen is the stub's served one. `serve_tidy(stub, ...)` serves the
library shell, the collections (albums and the rule schema the rule builder reads), the library
settings and every route of the tidy screens, and returns the `TidyData` a test reads to know what
is on screen and what was written. A test overrides a route with a later `stub.on(...)`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


sys.path.insert(0, str(Path(__file__).resolve().parent))
from collections_stub import serve_collections
from encoder_stub import serve_encoder
from fixtures.contract import fill, job
from fixtures.wire import library_model as model, privacy_settings
from holiday_stub import serve_holiday_places
from stub_data import LIBRARY_PREFIX


GB = 1000**3
MB = 1000**2
SENTENCE_STALE_SETTINGS = 'Your library settings were changed since you opened them.'
SENTENCE_READ_ONLY = (
    'Your photo folders are read-only for the server. Turn on the quarantine overlay in your '
    'install, then try again.'
)
SENTENCE_RULE_OFF = 'This rule is off; turn it on before you run it.'
SENTENCE_IMPORTS_LIST = (
    'Imports run from the command line, outside this page. Run an import again to bring in '
    'changes: what is already in stays as it is, and what you changed here is kept.'
)
SENTENCE_IMPORTS_EMPTY = (
    'Bring in a Google Takeout or an Immich library from the command line; the guide shows '
    'the steps.'
)
SENTENCE_RUN_BUSY = "A run of this library's rules is going on. Try again when it is done."
SENTENCE_NO_RULE = 'The library holds no such rule.'
SENTENCE_MERGE_REFUSED = 'The merge could not start: another operation holds these stacks.'
RECEIPTS_ID = '3d5f7a91-4b6c-4e80-9a2e-6c8d0f1b3a45'
KEYWORD_RULE_ID = '7a9c1e35-2b4d-4f68-8a0c-5e7f9b1d3c52'
NEW_EXPORT_ID = 'e1f2a3b4-5c6d-4e7f-8091-a2b3c4d5e6f7'

CATEGORIES = (
    (
        'duplicate_files',
        'Files that repeat a photo',
        38,
        160 * MB,
        0,
        0,
        'These are files on your folders. Nothing is removed from them.',
        None,
    ),
    (
        'near_copies',
        'Near copies',
        412,
        3 * GB,
        2 * GB,
        GB,
        'Emptying the trash frees 2.0 GB; 1.0 GB sit on your folders and only move.',
        {'collapse_stacks': False},
    ),
    (
        'utility',
        'Screenshots, receipts and whiteboards',
        96,
        410 * MB,
        410 * MB,
        0,
        'Emptying the trash frees 410 MB.',
        {'class_name': ['screenshot']},
    ),
    (
        'blurry',
        'Blurry photos',
        1204,
        5 * GB,
        3 * GB,
        2 * GB,
        'Emptying the trash frees 3.0 GB; 2.0 GB sit on your folders and only move.',
        {'quality': 'low'},
    ),
    (
        'large_videos',
        'Large videos',
        7,
        6 * GB,
        6 * GB,
        0,
        'Emptying the trash frees 6.0 GB. Open the videos page to look at them.',
        None,
    ),
)


def category(
    kind: str,
    title: str,
    count: int,
    size: int,
    freed: int,
    moved: int,
    sentence: str,
    filter_: dict[str, Any] | None,
) -> dict[str, Any]:
    return model(
        'CleanupCategory',
        kind=kind,
        title=title,
        count=count,
        count_capped=False,
        count_unknown=False,
        bytes=size,
        bytes_freed=freed,
        bytes_moved=moved,
        sentence=sentence,
        filter=fill('LibraryFilter', **filter_) if filter_ is not None else None,
    )


def duplicate_file(i: int) -> dict[str, Any]:
    return model(
        'DuplicateFile',
        image_id=f'dup{i:03d}',
        source_name='NAS photos' if i % 3 else 'Old phone',
        path=f'Trips/2019/IMG_{i:04d} (copy).JPG',
        size_bytes=4_200_000 + i * 1000,
    )


def quarantine_item(i: int, ready: bool) -> dict[str, Any]:
    return model(
        'QuarantineItem',
        item_id=f'{i:064x}',
        source_name='NAS photos',
        path=f'Trips/2018/IMG_{i:04d}.JPG',
        size_bytes=3_500_000 + i * 1000,
        quarantined_at=f'2026-10-{1 + i % 27:02d}T09:00:00Z',
        ready_to_delete=ready,
        state_label='Ready for you to delete' if ready else 'Held for 30 days',
    )


TRIGGERS = [
    ('ingested', 'When a photo is added'),
    ('text_read', 'When text is read'),
    ('meanings_done', 'When the things in a photo are found'),
    ('person_confirmed', 'When a person is confirmed in a photo'),
]
ACTIONS = [
    ('add_to_album', 'Add to an album', 'album'),
    ('add_keyword', 'Add a keyword', 'keyword'),
    ('set_favourite', 'Make a favorite', None),
    ('archive', 'Archive', None),
]


def automation(
    rule_id: str, title: str, trigger: str, actions: list[dict[str, Any]], **over: Any
) -> dict[str, Any]:
    fields = {
        'title': title,
        'enabled': True,
        'trigger': {'kind': trigger},
        'filter': {'match': 'all', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]},
        'actions': actions,
        'rule_id': rule_id,
        'revision': 2,
        **over,
    }
    return model('Automation', **fields)


def run_row(i: int, action_id: str, undone: bool = False) -> dict[str, Any]:
    return model(
        'AutomationRun',
        op_id=f'op-run-{i}',
        action_id=action_id,
        action='add_to_album',
        n_photos=12 + i,
        ran_at=f'2026-11-{10 + i:02d}T10:05:00Z',
        undone=undone,
        sentence=f'Added {12 + i} photos to Receipts.',
    )


def imported_item(i: int) -> dict[str, Any]:
    return model(
        'ImportedItem',
        source_kind='takeout' if i % 2 else 'immich',
        source_label='Google Takeout' if i % 2 else 'Immich',
        subject_kind='photo' if i % 4 else 'album',
        subject_label='Photo' if i % 4 else 'Album',
        source_ref=f'Google Photos/Trip/IMG_{i:04d}.JPG',
        image_id=f'imp{i:03d}',
        album_id=None,
        imported_at=f'2026-11-{1 + i % 27:02d}T09:00:00Z',
        op_id=f'op-imp-{i}',
    )


@dataclass
class TidyData:
    """What `serve_tidy` serves and what the screens wrote."""

    categories: list[dict[str, Any]]
    duplicates: list[dict[str, Any]]
    quarantine: dict[str, Any]
    storage_tree: dict[str, Any]
    settings: dict[str, Any]
    policy: str
    automations: dict[str, dict[str, Any]]
    runs: dict[str, list[dict[str, Any]]]
    imports: list[dict[str, Any]]
    merges: list[dict[str, Any]] = field(default_factory=list)
    restored: list[list[str]] = field(default_factory=list)
    undone: list[str] = field(default_factory=list)
    zips: list[dict[str, Any]] = field(default_factory=list)
    exports: dict[str, dict[str, Any]] = field(default_factory=dict)
    builds: int = 0
    puts: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    previews: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    started: list[str] = field(default_factory=list)
    run_busy: bool = False
    next_op: int = 1
    lib: Any = None


def make_data(*, empty: bool = False, many: bool = False, quarantine: bool = True) -> TidyData:
    cats = [category(*c) for c in CATEGORIES]
    if empty:
        for c in cats:
            c.update(count=0, bytes=0, bytes_freed=0, bytes_moved=0)
    n_dups = 250 if many else 38
    items = (
        [quarantine_item(i, ready=i < 2) for i in range(12 if many else 5)] if quarantine else []
    )
    album_action = model(
        'AutomationAction',
        kind='add_to_album',
        action_id='act-1',
        album_id='a-family',
        keyword=None,
    )
    key_action = model(
        'AutomationAction',
        kind='add_keyword',
        action_id='act-2',
        album_id=None,
        keyword='Paperwork',
    )
    rules = {
        RECEIPTS_ID: automation(RECEIPTS_ID, 'Receipts to Family', 'text_read', [album_action]),
        KEYWORD_RULE_ID: automation(
            KEYWORD_RULE_ID, 'Invoices get a keyword', 'ingested', [key_action], enabled=False
        ),
    }
    return TidyData(
        categories=cats,
        duplicates=[duplicate_file(i) for i in range(n_dups)],
        quarantine=model(
            'Quarantine',
            enabled=quarantine,
            days=30,
            items=items,
            refusals=['IMG_0007.JPG was not moved: its folder is read-only.'] if many else [],
            sentence='Files are moved into a hidden folder of their source and never deleted.',
            total=len(items),
        ),
        storage_tree=model(
            'StorageTree',
            enabled=False,
            template='{yyyy}/{yyyy}-{MM}-{dd}/{filename}',
            n_links=0,
            n_pending=0,
            last_built_at=None,
            refusal=None,
            sentence='Share the tree read-only: its files are the originals.',
        ),
        settings=fill(
            'LibrarySettings',
            language='en',
            language_options=['en'],
            time_zone_options=[],
            quarantine=quarantine,
            quarantine_days=30,
            storage_tree=False,
            storage_tree_template='{yyyy}/{yyyy}-{MM}-{dd}/{filename}',
            revision=3,
        ),
        policy='store',
        automations=rules,
        runs={
            RECEIPTS_ID: [run_row(i, 'act-1', undone=i == 2) for i in range(4 if not many else 40)],
            KEYWORD_RULE_ID: [],
        },
        imports=[imported_item(i) for i in range(30 if many else 6)],
    )


def paged(rows: list[dict[str, Any]], query: dict[str, list[str]], key: str, **extra: Any) -> Any:
    start = int(query.get('cursor', ['0'])[0])
    limit = int(query.get('limit', ['100'])[0])
    end = min(len(rows), start + limit)
    return {
        'next_cursor': str(end) if end < len(rows) else None,
        'total': len(rows),
        'total_capped': False,
        'total_unknown': False,
        key: rows[start:end],
        **extra,
    }


def _query(request: Any) -> dict[str, list[str]]:
    return parse_qs(urlparse(request.url).query)


def job_ref(kind: str, label: str, job_id: str) -> dict[str, Any]:
    return fill('JobRefWire', kind=kind, kind_label=label, id=job_id, label=label)


def serve_tidy(
    stub: Any,
    data: TidyData | None = None,
    *,
    empty: bool = False,
    many: bool = False,
    quarantine: bool = True,
    no_rules: bool = False,
    no_imports: bool = False,
) -> TidyData:
    """Serve the library, its collections, the settings and every tidy route."""
    d = data or make_data(empty=empty, many=many, quarantine=quarantine)
    if no_rules:
        d.automations.clear()
    if no_imports:
        d.imports.clear()
    d.lib = serve_collections(stub).lib
    # The library settings page also reads the search model and what things in photos say.
    serve_encoder(stub)
    serve_holiday_places(stub)
    stub.on(
        'GET',
        r'/library/meanings/status$',
        model(
            'MeaningStatus',
            state='off',
            reason='Things in photos are off.',
            model=None,
            n_meanings=0,
            n_not_measured=0,
            last_run_at=None,
        ),
    )

    def op(dry_run: bool, n: int, **changes: int) -> dict[str, Any]:
        op_id = None
        if not dry_run:
            op_id = f'op-tidy-{d.next_op}'
            d.next_op += 1
        return {
            'dry_run': dry_run,
            'n_photos': n,
            'changes': changes,
            'op_id': op_id,
            'job_id': None,
        }

    # Clean up
    stub.on('GET', r'/library/cleanup$', lambda r, m: {'categories': d.categories})
    stub.on(
        'GET',
        r'/library/cleanup/duplicate_files(\?|$)',
        lambda r, m: paged(
            d.duplicates,
            _query(r),
            'files',
            sentence='These are files on your folders. The product never removes them.',
        ),
    )

    def merge(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        d.merges.append(body)
        n_stacks = len(body['stack_ids'] or []) or 41
        done = 'Kept the best of' if not body['dry_run'] else 'Would keep the best of'
        return {
            **op(body['dry_run'], n_stacks * 3, trashed=n_stacks * 2),
            'n_stacks': n_stacks,
            'n_trashed': n_stacks * 2,
            'n_skipped': 1,
            'capped': False,
            'skipped': [
                {
                    'stack_id': 'stack-held',
                    'reason': 'model_used',
                    'reason_label': 'A trained model used a photo of this stack, so none of it goes to the trash.',
                }
            ],
            'sentence': f'{done} {n_stacks} stacks; {n_stacks * 2} photos go to the trash.',
        }

    stub.on('POST', r'/library/cleanup/merge$', merge)

    def undo(_request: Any, match: Any) -> Any:
        d.undone.append(match.group(1))
        return {'dry_run': False, 'n_media': 0, 'samples': [], 'op_id': None, 'job_id': None}

    stub.on('POST', r'/library/operations/([^/]+)/undo$', undo)

    # Quarantine
    def quarantine_page(request: Any, _m: Any) -> Any:
        q = d.quarantine
        page = paged(q['items'], _query(request), 'items')
        return {**q, **page}

    stub.on('GET', r'/library/quarantine(\?|$)', quarantine_page)

    def restore(request: Any, _m: Any) -> Any:
        ids = request.post_data_json['item_ids']
        d.restored.append(ids)
        d.quarantine['items'] = [i for i in d.quarantine['items'] if i['item_id'] not in ids]
        d.quarantine['total'] = len(d.quarantine['items'])
        return op(False, len(ids))

    stub.on('POST', r'/library/quarantine/restore$', restore)

    # Zip exports: the second read finds the file written
    allowed = {
        'store': ['keep', 'coarse', 'drop', 'strip'],
        'store_coarse': ['coarse', 'drop', 'strip'],
        'drop': ['drop', 'strip'],
    }
    words = {
        'keep': ('Keep the place', 'Each copy says where its photo was taken.'),
        'coarse': (
            'Blur the place',
            'Positions in the copies are rounded to about 1 km, and place names below the city are removed.',
        ),
        'drop': ('Remove the place', 'No position or place name is left in the copies.'),
        'strip': (
            'Only the picture',
            'Every detail is removed from the copies. Only the picture, its color profile and its orientation are left.',
        ),
    }

    def selected(parts: list[dict[str, Any]]) -> int:
        """How many photos the selection holds: named photos, or the photos of its month buckets."""
        n = 0
        for part in parts:
            n += len(part.get('image_ids') or [])
            for key in part.get('buckets') or []:
                n += d.lib.month(key).count
        return n

    def estimate(request: Any, _m: Any) -> Any:
        n_photos = selected(request.post_data_json['parts'])
        return model(
            'ZipEstimate',
            choices=[
                model(
                    'ZipChoice',
                    value=v,
                    label=words[v][0],
                    help=words[v][1],
                    allowed=v in allowed[d.policy],
                    reason=None
                    if v in allowed[d.policy]
                    else "The library's location policy does not allow this choice.",
                )
                for v in ('keep', 'coarse', 'drop', 'strip')
            ],
            n_photos=n_photos,
            n_photos_capped=False,
            size_bytes=n_photos * 4_200_000,
            refusal=None,
            sentence=f'The zip will hold {n_photos} photos, about {n_photos * 4.2:.0f} MB. It is kept for 72 hours.',
        )

    stub.on('POST', r'/library/exports/zip/estimate$', estimate)

    def start_zip(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        d.zips.append(body)
        export_id = f'{NEW_EXPORT_ID[:-2]}{len(d.zips):02d}'
        d.exports[export_id] = {'reads': 0, 'body': body}
        return job_ref('library_zip', 'Zip of your photos', export_id)

    stub.on('POST', r'/library/exports/zip$', start_zip)

    def read_export(_request: Any, match: Any) -> Any:
        export_id = match.group(1)
        row = d.exports[export_id]
        row['reads'] += 1
        done = row['reads'] > 1
        body = row['body']
        n_photos = selected(body['parts'])
        size_mb = f'{n_photos * 4.2:.0f} MB'
        return model(
            'ZipExport',
            export_id=export_id,
            state='completed' if done else 'running',
            state_label='Ready' if done else 'Writing the zip',
            n_photos=n_photos,
            progress_photos=n_photos if done else n_photos // 2,
            location=body['location'],
            sidecars=body['sidecars'],
            size_bytes=n_photos * 4_200_000 if done else None,
            file_url=f'{LIBRARY_PREFIX}/library/exports/{export_id}/file' if done else None,
            expires_at='2026-11-30T10:00:00Z' if done else None,
            sentence=f'The zip is ready ({size_mb}). It is kept for 72 hours.'
            if done
            else f'Writing {n_photos // 2} of {n_photos} photos.',
        )

    stub.on('GET', r'/library/exports/(?!template$)([^/]+)$', read_export)

    # Readable folder tree and the settings
    stub.on('GET', r'/library/storage_tree$', lambda r, m: d.storage_tree)

    def build_tree(_request: Any, _m: Any) -> Any:
        d.builds += 1
        return job_ref('library_storage_tree', 'Readable folder tree', 'job-tree-1')

    stub.on('POST', r'/library/storage_tree/build$', build_tree)
    stub.on(
        'GET',
        r'/jobs/(job-tree-\d+)$',
        lambda _r, m: job(m.group(1), 'completed', kind='library_storage_tree'),
    )
    stub.on('GET', r'/library/settings$', lambda r, m: d.settings)
    # The Privacy section reads the privacy settings.
    stub.on('GET', r'/privacy$', lambda *_: privacy_settings())

    def patch_settings(request: Any, _m: Any) -> Any:
        body = request.post_data_json
        if body['expected_revision'] != d.settings['revision']:
            return (409, {'detail': SENTENCE_STALE_SETTINGS})
        changes = {k: v for k, v in body.items() if k != 'expected_revision'}
        if changes.get('quarantine') is True and d.quarantine.get('read_only'):
            return (422, {'detail': SENTENCE_READ_ONLY})
        d.settings = {**d.settings, **changes, 'revision': d.settings['revision'] + 1}
        if 'quarantine' in changes:
            d.quarantine['enabled'] = changes['quarantine']
        if 'storage_tree' in changes:
            d.storage_tree['enabled'] = changes['storage_tree']
        if 'storage_tree_template' in changes:
            d.storage_tree['template'] = changes['storage_tree_template']
        return d.settings

    stub.on('PATCH', r'/library/settings$', patch_settings)

    # Imports
    stub.on(
        'GET',
        r'/library/imports(\?|$)',
        lambda r, m: paged(
            d.imports,
            _query(r),
            'imports',
            sentence=SENTENCE_IMPORTS_LIST if d.imports else SENTENCE_IMPORTS_EMPTY,
        ),
    )

    # Rules with actions
    stub.on(
        'GET',
        r'/library/automations(\?|$)',
        lambda r, m: paged(
            list(d.automations.values()),
            _query(r),
            'automations',
            triggers=[
                model('AutomationOption', kind=k, label=label, needs=None) for k, label in TRIGGERS
            ],
            actions=[
                model('AutomationOption', kind=k, label=label, needs=needs)
                for k, label, needs in ACTIONS
            ],
            max_actions=10,
        ),
    )

    def put_rule(request: Any, match: Any) -> Any:
        rule_id = match.group(1)
        body = request.post_data_json
        d.puts.append((rule_id, body))
        old = d.automations.get(rule_id)
        actions = [
            {**a, 'action_id': a.get('action_id') or f'act-new-{i}'}
            for i, a in enumerate(body['actions'])
        ]
        saved = {
            **body,
            'actions': actions,
            'rule_id': rule_id,
            'revision': (old['revision'] + 1) if old else 1,
        }
        d.automations[rule_id] = saved
        d.runs.setdefault(rule_id, [])
        return saved

    stub.on('PUT', r'/library/automations/([^/]+)$', put_rule)

    def delete_rule(_request: Any, match: Any) -> Any:
        d.deleted.append(match.group(1))
        d.automations.pop(match.group(1), None)
        return (204, '', 'text/plain')

    stub.on('DELETE', r'/library/automations/([^/]+)$', delete_rule)

    def preview(request: Any, match: Any) -> Any:
        d.previews.append((match.group(1), request.post_data_json))
        return model(
            'AutomationPreview',
            n_photos=38,
            n_photos_capped=False,
            n_photos_unknown=False,
            sentence='The rule would act on 38 photos now.',
        )

    stub.on('POST', r'/library/automations/([^/]+)/preview$', preview)

    def run_now(_request: Any, match: Any) -> Any:
        rule = d.automations.get(match.group(1))
        if rule is None:
            return (404, {'detail': {'error': 'not_found', 'message': SENTENCE_NO_RULE}})
        if not rule['enabled']:
            return (422, {'detail': {'error': 'validation_failed', 'message': SENTENCE_RULE_OFF}})
        if d.run_busy:
            return (
                409,
                {
                    'detail': {
                        'error': 'job_busy',
                        'message': SENTENCE_RUN_BUSY,
                        'active_job_id': 'job-rules-1',
                    }
                },
            )
        d.started.append(match.group(1))
        return (
            202,
            {
                'kind': 'library_automation',
                'kind_label': 'Run the rules',
                'id': f'job-rules-{len(d.started) + 1}',
                'label': rule['title'],
                'started_at': None,
            },
        )

    stub.on('POST', r'/library/automations/([^/]+)/run$', run_now)
    stub.on(
        'GET',
        r'/jobs/(job-rules-\d+)$',
        lambda _r, m: job(m.group(1), 'completed', kind='library_automation'),
    )
    stub.on(
        'GET',
        r'/library/automations/([^/]+)/runs(\?|$)',
        lambda r, m: paged(d.runs.get(m.group(1), []), _query(r), 'runs'),
    )
    return d
