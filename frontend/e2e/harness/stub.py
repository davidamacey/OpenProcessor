"""The fail-closed `{api_prefix}` stub, its served defaults and the `stub`
fixture."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from fixtures.contract import cluster_card, cluster_facets, embedding_spaces, fill, image_detail
from fixtures.wire import (
    REGION_PROFILE,
    REGION_TAB_LABEL,
    library_model,
    make_item,
    plate_text_words,
    projects_response,
    review_tab,
    review_tabs,
    session_info,
)
from harness.assets import serve_app_through_harness
from harness.constants import API_PREFIX, TRANSPARENT_GIF


HandlerResult = Any  # dict/list (-> 200 json) | tuple[int, Any] | tuple[int, Any, str] | tuple[int, Any, str, dict[str, str]]
Handler = Callable[[Any, 're.Match[str]'], HandlerResult]

REPROCESS_VOCABULARY: dict = {
    'scopes': [
        {'id': i, 'label': label, 'description': f'{label}: served description'}
        for i, label in [
            ('detect', 'Find objects'),
            ('pose', 'Poses'),
            ('obb', 'Rotated boxes'),
            ('classify', 'Classification'),
            ('open_vocab', 'Find by description'),
            ('region', 'Region stage'),
            ('vlm', 'Vision model'),
            ('embed', 'Compute vectors'),
            ('faces', 'Faces'),
            ('expressions', 'Blinks and smiles'),
            ('ocr', 'Text'),
            ('signals', 'Colors and sharpness'),
            ('focus', 'Focus map'),
        ]
    ],
    'filter_fields': [],
    'job_statuses': [],
    'lock_reasons': [
        {'id': i, 'label': label, 'description': f'{label}: served description'}
        for i, label in [
            ('human_label', 'Human label'),
            ('validated', 'Validated'),
            ('imported', 'Imported'),
            ('test_holdout', 'Test holdout'),
        ]
    ],
}


def resource_link(link_id, label, url, kind='service', status=None, hint='', reachable=None):
    """One served `GET /settings` `resource_links` entry."""
    return {
        'id': link_id,
        'label': label,
        'url': url,
        'kind': kind,
        'hint': hint,
        'reachable': reachable,
        'status': status or ('configured' if url else 'not_configured'),
    }


# The backend's path-relative docs entries (same-origin nginx proxies).
DOCS_RESOURCE_LINKS = [
    resource_link('swagger', 'API reference (Swagger UI)', '/docs', 'docs'),
    resource_link('redoc', 'API reference (ReDoc)', '/redoc', 'docs'),
    resource_link('openapi_json', 'OpenAPI JSON', '/openapi.json', 'docs'),
]


UNDERSTOOD_NOTHING_NOTE = (
    'Nothing here matched a person, place or date, so the words were searched as typed.'
)
ADEQUACY_WORDS = {'block': 'Too few', 'warn': 'Borderline', 'ok': 'Enough'}


def _with_class_words(node: Any) -> Any:
    """A served class row carries its `display_name` (and a stats row its `adequacy_label`).

    The stubs in this suite are hand-written class rows from before those fields; the real server
    always sends them, so a row that lacks one gets the words the server would give it (the class
    id spelt out, `src/domain/display_names.py`).
    """
    if isinstance(node, list):
        return [_with_class_words(n) for n in node]
    if not isinstance(node, dict):
        return node
    out = {k: _with_class_words(v) for k, v in node.items()}
    name = out.get('class_name')
    if isinstance(name, str) and 'class_id' in out and not out.get('display_name'):
        out['display_name'] = name.replace('_', ' ').capitalize()
    adequacy = out.get('adequacy')
    if adequacy in ADEQUACY_WORDS and 'aug_target' in out and not out.get('adequacy_label'):
        out['adequacy_label'] = ADEQUACY_WORDS[adequacy]
    return out


# The same file `src/lib/test/fixtures` serves the unit tests, so a stub and a test never disagree on the view.
_WORKSPACE_PROCESSING = json.loads(
    (
        Path(__file__).resolve().parents[2] / 'src/lib/test/fixtures/processingServed.json'
    ).read_text()
)['workspace_detect_cluster_label']


class Stub:
    """Fail-closed router for `{api_prefix}/**`.

    Tests register handlers with `.on(method, path_regex, handler_or_body)`.
    `path_regex` is matched (via `re.search`) against the URL path with the
    query string stripped. The most-recently-registered matching handler
    wins, so a test can override a default (e.g. the built-in image/health
    handlers) by registering a more specific or later pattern.
    """

    def __init__(self, page: Any, api_prefix: str = API_PREFIX) -> None:
        self.page = page
        self.api_prefix = api_prefix
        self._handlers: list[tuple[str, re.Pattern[str], Handler | HandlerResult]] = []
        self.handled: list[tuple[str, str]] = []
        self.unhandled: list[tuple[str, str]] = []
        # Every mutating (non-GET) call, in order: (method, path, parsed_json_body_or_None).
        self.calls: list[tuple[str, str, Any]] = []
        # A handler (default or test-registered) raising is itself a bug in
        # the stub, not the app under test — recorded and asserted on so it
        # fails the test loudly instead of the route just hanging.
        self.handler_errors: list[str] = []
        # A test that proves a page asks the API nothing sets this; the check that a stub fired
        # (a wrong prefix would pass silently) is then replaced by `unhandled == []`.
        self.expects_no_requests = False
        # A request that carried more than one content-type value (the same name sent twice,
        # which the browser joins as `application/json, application/json`). A real FastAPI
        # then reads the JSON body as a string and answers 422, so the stub answers 415 and
        # the test fails at teardown instead of passing against a lenient fake.
        self.bad_content_types: list[str] = []

        # Defaults every test needs; tests may override with a later `.on(...)`
        # (dispatch checks the most-recently-registered handler first).
        # The four below are fetched by the root layout on EVERY route, not
        # just the page under test — every test would otherwise have to
        # know and stub them individually.
        # The served region profile gates every region feature; the
        # default deployment has one (the neutral widget/tag domain).
        # e2e/stubbed/test_no_region_profile.py overrides it with None.
        # P1 projects cutover: the GLOBAL project list, read once by the
        # root layout's bootstrap before anything scoped fires. Every
        # scoped request in the app is then built from this project's own
        # served `prefix` (`{api_prefix}/projects/default`) — matched by
        # every OTHER `.on(...)` pattern below purely by suffix, so this
        # is the only project-aware default the stub needs.
        self.on(
            'GET',
            rf'^{re.escape(api_prefix)}/projects$',
            projects_response(api_prefix),
        )
        # The root layout asks who is signed in before anything else, on every route but the
        # sign-in and setup pages: the default is the install owner, so every existing test runs
        # signed in. `test_signin_account.py` overrides it (a 401 `not_signed_in` for no session).
        self.on('GET', rf'^{re.escape(api_prefix)}/auth/session$', session_info())
        # The Ingest page's browser upload and the account's Profile tab read the person's space on every
        # visit; the default is the contract's own example, a person with a 200 GB limit.
        self.on(
            'GET',
            rf'^{re.escape(api_prefix)}/account/usage$',
            fill(
                'UsageView',
                used_bytes=48_000_000_000,
                quota_bytes=200_000_000_000,
                bytes_left=152_000_000_000,
                fraction=0.24,
                sentence='You have used 48 GB of your 200 GB.',
            ),
        )
        # The person's interface preferences (tile size per family of grids, folded sidebar groups):
        # every library screen reads them, and a change is kept for the rest of the test as the
        # server keeps it, so a reload shows what was chosen. A test that checks the wire reads
        # `stub.calls`.
        self.ui_preferences: dict[str, Any] = {
            'tile_size': dict.fromkeys(
                ('timeline', 'search', 'collections', 'people', 'duplicates', 'workspace'), 2
            ),
            'sidebar': {'collapsed_groups': []},
        }
        self.on('GET', rf'^{re.escape(api_prefix)}/account/ui_preferences$', self._read_preferences)
        self.on(
            'PATCH', rf'^{re.escape(api_prefix)}/account/ui_preferences$', self._change_preferences
        )
        self.on('GET', r'/health$', {'status': 'ok', 'region_profile': REGION_PROFILE})
        # The About dialog and the sign-in footer read the deployment facts (global, no project).
        self.on('GET', rf'^{re.escape(api_prefix)}/about$', library_model('AboutInfo'))
        # The capability document every screen reads once (the example: every feature on).
        self.on(
            'GET',
            rf'^{re.escape(api_prefix)}/system/capabilities$',
            library_model('SystemCapabilities'),
        )
        self.on('GET', r'(thumbnail|region_thumbnail|preview|/source)(/|$|\?)', self._image)
        # Where the box sits inside the preview picture (`CropPreviewBox`); a test that cares
        # about the placement registers its own.
        self.on(
            'GET',
            r'/crops/[^/]+/preview_box(\?|$)',
            fill('CropPreviewBox', box=[0.25, 0.25, 0.75, 0.75]),
        )
        # `/review`'s source panel (SourceImageOverlay.svelte) fetches
        # `/images/{id}` and then the clean `/images/{id}/file` on every
        # visit — same "every test needs this" rationale as the four
        # defaults above. A test that cares about the overlay's actual
        # boxes registers its own, more specific `.on(...)` for the detail
        # (later registration wins).
        self.on('GET', r'/images/[^/]+$', self._image_detail)
        self.on('GET', r'/images/[^/]+/file(/|$|\?)', self._image)
        # The Workspace details panel reads the focused item and its history on every
        # Review and Detections visit; a test that cares registers its own (later wins).
        self.on('GET', r'/crops/(?!locate$)([^/]+)$', self._crop)
        self.on('GET', r'/crops/([^/]+)/history$', self._crop_history)
        # The image editor locates its image in the list it came from on every visit; the
        # default is an image outside any list (the editor works without the filmstrip).
        self.on(
            'GET',
            r'/images/locate(\?|$)',
            fill(
                'ImageLocate',
                in_view=False,
                index=None,
                cursor_before=None,
                cursor_after=None,
                previous_image_id=None,
                reason='filtered_out',
                reason_message='The image is not in the current filtered view.',
            ),
        )
        self.on('GET', r'(/events|/stream)(/|$|\?)', (204, '', 'text/plain'))
        # The photo viewer's beacon posts on every opened photo; no page may fail closed on it.
        self.on('POST', r'/library/photos/viewed$', (204, '', 'text/plain'))
        # Every person page reads the shared-people panel; a library that nobody shares with has
        # nothing to propose. A test that checks the panel registers its own.
        self.on(
            'GET',
            r'/library/people/[^/]+/links$',
            library_model('PersonLinks', links=[], sentence=None),
        )
        self.on('GET', r'/methods(\?|$)', {'strategies': [], 'flags': {}})
        # /clusters/[id] lists the assist runs for the viewed cluster on every visit.
        self.on('GET', r'/assist/runs(\?|$)', {'runs': []})
        # The clusters page probes the auto-label loop panel on every visit.
        self.on('GET', r'/assist/loops(\?|$)', {'loops': []})
        # The dashboard and /ingest cluster-run panel list the serving partition;
        # the search box lists the project's ready embedding spaces (one: no picker).
        self.on('GET', r'/clusters/partitions(\?|$)', fill('ClusterPartitionList', partitions=[]))
        self.on('GET', r'/embedding/spaces(\?|$)', embedding_spaces())
        # ...and reads its facet counts; a test that checks chips overrides this.
        self.on('GET', r'/clusters/([^/]+)/facets$', self._empty_facets)
        # The served card of one cluster (the detail header); a test that cares overrides it.
        self.on('GET', r'/clusters/(?!partitions$|representatives$)([^/]+)$', self._card)
        # S1 fix (visual audit 2026-09-24): `/review` now reads the
        # deployment's pinned curation defaults (`curationSettingsStore`)
        # so StrategyBar can flag a zero-coverage pinned sort — fired on
        # every `/review` mount, same "every test needs this default"
        # rationale as `/methods` above. `getCurationSettings` (api.ts)
        # requests the UNPREFIXED `/settings` path, not `/curation/settings`
        # — matches `test_curation_settings.py`'s own stub pattern
        # (`r"/settings(\?|$)"`), which is deliberately looser than most
        # patterns here to also match that bare path under `{api_prefix}`.
        # `test_curation_settings.py` overrides this per-test.
        self.on(
            'GET',
            r'/settings(\?|$)',
            {
                'defaults': {},
                'updated_at': None,
                'updated_by': None,
                'resource_links': DOCS_RESOURCE_LINKS,
            },
        )
        self.on('GET', r'/class_sources(\?|$)', {'class_sources': []})
        # The Workspace reads the curation loop (its default view) and the ignore
        # reasons on every visit, and counts its selection through the server.
        self.on(
            'GET',
            r'/next_steps(\?|$)',
            fill('WorkflowSteps', steps=[], next=None, workspace_default_view='clusters'),
        )
        self.on(
            'GET',
            r'/exclude_reasons(\?|$)',
            fill(
                'ExcludeReasonList',
                reasons=[
                    {'id': 'ignore', 'label': 'Ignore (generic)', 'confirm': None},
                    {'id': 'blurry', 'label': 'Blurry', 'confirm': None},
                    {
                        'id': 'left_out_of_training',
                        'label': 'Left out of the training set',
                        'confirm': 'It leaves the training set. You can put it back.',
                    },
                ],
            ),
        )
        self.on('POST', r'/selection/summary$', self._selection_summary)
        # What the project processes, which the shell reads to say what a stage that is off costs: the
        # served view of a workspace, the backend's own answer (the file the vitest fixtures read).
        self.on('GET', r'/processing$', _WORKSPACE_PROCESSING)
        self.on(
            'GET',
            r'/regions/statuses(\?|$)',
            {
                'statuses': [],
                'confirm_status': 'detected',
                'reject_status': 'no_region_visible',
                'false_positive_status': 'false_positive',
            },
        )
        # The deployment-configured detector/
        # segmenter/verifier vocabulary. Shapes lifted from the vendored
        # OpenAPI description (contracts/openapi/curation.json,
        # `/curation/regions/vocabulary`) — `{detectors, region_sources,
        # chain_actors}`, each a list of `{id, label, role, filterable?}`.
        # Defaults are the neutral fixture domain's detector ids (a tag
        # detector and segmenter, audit §4.4) so the region gallery's
        # detector filter and provenance chips render sensibly without
        # every test having to stub the endpoint itself.
        self.on(
            'GET',
            r'/regions/vocabulary(\?|$)',
            {
                'detectors': [
                    {
                        'id': 'tag_detector_v1',
                        'label': 'Tag detector',
                        'role': 'detector',
                        'filterable': True,
                    },
                    {
                        'id': 'tag_segmenter',
                        'label': 'Tag segmenter',
                        'role': 'segmenter',
                        'filterable': True,
                    },
                    {'id': 'human', 'label': 'Human', 'role': 'human', 'filterable': True},
                ],
                'region_sources': [
                    {'id': 'detector', 'label': 'Detector', 'role': 'detector'},
                    {'id': 'segmenter', 'label': 'Segmenter', 'role': 'segmenter'},
                ],
                'chain_actors': [
                    {'id': 'tag_verifier', 'label': 'Tag verifier', 'role': 'verifier'},
                ],
                # Labeled
                # `region_rejection_reason` vocabulary. Empty by default —
                # unlike detectors/chain_actors above, no shared default
                # data is needed for most tests (the rejection-styled
                # candidate badge/Reason row is exercised by dedicated
                # tests that stub their own entries), and an empty list
                # keeps the pre-existing wording ("rejected candidate ·
                # confirm to accept") unchanged for every test that
                # doesn't care about kind-based styling.
                'rejection_reasons': [],
                'region_profile': REGION_PROFILE,
            },
        )
        # The served queues (contracts/openapi/curation.json, `/curation/review/tabs`): the
        # three plain queues and the region queue, labelled by the region profile's display
        # name. The audit queue is absent, as it is without a pending sample.
        self.on(
            'GET',
            r'/review/tabs(\?|$)',
            review_tabs(
                review_tab('to_label', 'To label'),
                review_tab('check_machine', 'Check machine labels'),
                review_tab('disagreements', 'Disagreements'),
                review_tab('regions', REGION_TAB_LABEL),
            ),
        )
        self.on('GET', r'/bakeoff/runs(\?|$)', {'runs': []})
        # /ingest's own page reads its status table and its config on
        # mount; defaults so a route sweep through /ingest never 501s.
        self.on('GET', r'/ingest/status(\?|$)', {'total': 0, 'by_source': [], 'by_day': []})
        self.on(
            'GET',
            r'/ingest/sources(\?|$)',
            {
                'items': [],
                's3_configured': False,
                's3_allowed': [],
                'default_batch_size': 16,
                'default_concurrency': 16,
                'default_watch_interval_s': 60,
                'min_watch_interval_s': 10,
                'poll_after_s': 5,
            },
        )
        self.on(
            'GET',
            r'/ingest/config(\?|$)',
            {
                'upload': {
                    'enabled': True,
                    'max_images_per_request': 128,
                    'max_bytes_per_request': 268435456,
                    'accepted_extensions': ['.jpg', '.jpeg', '.png'],
                    'persists_bytes': True,
                    'direct': False,
                },
                'batch': {'enabled': True, 'max_items': 256, 'source_roots': []},
                'region_drain': {'poll_interval_s': 10, 'stable_polls': 3},
                # v0.4.0: no detector reported and the live default policy
                # (revision 0, nothing filtered, embed every item).
                'detector': None,
                'policy': {
                    'detect': {
                        'min_confidence': None,
                        'min_box_area_frac': None,
                        'max_per_image': None,
                        'classes': None,
                        'exclude_classes': [],
                        'class_resolution': 'proposal',
                    },
                    'embedding': {
                        'min_confidence': None,
                        'min_box_area_frac': None,
                        'max_per_image': None,
                        'mode': 'all',
                        'classes': [],
                    },
                    'detector': None,
                    'revision': 0,
                },
            },
        )
        # The root layout's `loadKeymap()` fires `GET {prefix}/keymap`
        # on EVERY route now, same "every existing test needs a default"
        # rationale as `/bakeoff/runs`/`/ingest/status` above. Defaults to a
        # 404 — what the tests were written against — so
        # every existing test stays green without editing each one;
        # `test_keymap.py` overrides this per-test with a served document.
        self.on('GET', r'/keymap(\?|$)', (404, {'detail': 'not found'}))
        # Projects P2 (§5.1): the `/p/[project]` layout reads the active
        # project's served pipeline-pause flag (`GET {prefix}/pause`) on
        # EVERY route for the switcher's chip, and `/projects` reads it
        # for every selectable row. Default: not paused.
        # `test_projects_pause.py` overrides it with a stateful stub.
        self.on('GET', r'/pause$', self._pause_state)
        # The words of plate text, read by the text screens and by a box's panel.
        self.on('GET', r'/plate_text/words$', plate_text_words())
        # /ingest, the item-detail panel
        # and the cluster toolbar probe `GET {prefix}/datasets/formats`
        # once per project. Defaults to a 404 — a backend without
        # dataset import, where every import surface is absent — so existing tests stay
        # green; test_dataset_import.py overrides it with served formats.
        self.on('GET', r'/datasets/formats(\?|$)', (404, {'detail': 'Not Found'}))
        # The Reprocess dialog and the lock badge read the served
        # `reprocess` block of `GET {prefix}/config/vocabulary` (only once
        # import is served); tests that need the full vocabulary override it.
        self.on('GET', r'/config/vocabulary(\?|$)', (200, {'reprocess': REPROCESS_VOCABULARY}))
        # /settings and the pack pages probe
        # `GET {prefix}/prompt_packs` once per project. Defaults to a 404 —
        # a backend without prompt packs, where every pack surface is absent — so
        # existing tests stay green; test_prompt_packs.py overrides it.
        self.on('GET', r'/prompt_packs(\?|$)', (404, {'detail': 'Not Found'}))
        # /settings and the profile pages probe
        # `GET {prefix}/region_profiles` once per project. Defaults to a
        # 404 — a backend without region profiles, where every profile surface is
        # absent — so existing tests stay green; test_region_profiles.py
        # overrides it.
        self.on('GET', r'/region_profiles(\?|$)', (404, {'detail': 'Not Found'}))
        # the Settings card and /models probe the
        # GLOBAL `GET {prefix}/vlm/endpoints` once. Defaults to a 404 — a
        # backend without the VLM registry — so existing tests stay green; the
        # VLM specs override it.
        self.on('GET', r'/vlm/endpoints(\?|$)', (404, {'detail': 'Not Found'}))
        # P4 (combine projects): `/projects` probes
        # `GET {prefix}/projects/combine/<sentinel>` once. A plain 404 is the
        # "router not mounted" shape; Track B specs override it.
        self.on('GET', r'/projects/combine/[^/?]+(\?|$)', (404, {'detail': 'Not Found'}))
        # OpenProcessor v0.4.0 reads
        # (v0.4.0 backend deltas, item 8).
        # Default 404s so existing tests keep their zero-unhandled guarantee
        # once the tracks add these reads: `/open_vocab` is the open-vocab
        # editor's gate (404 = absent); the region stage, detections summary
        # and ingest policy reads render their error line. Each track's
        # specs override these with `stub.on(...)`.
        self.on('GET', r'/open_vocab(\?|$)', (404, {'detail': 'Not Found'}))
        self.on('GET', r'/region_stage(\?|$)', (404, {'detail': 'Not Found'}))
        self.on('GET', r'/detections/summary(\?|$)', (404, {'detail': 'Not Found'}))
        self.on('GET', r'/ingest/policy(\?|$)', (404, {'detail': 'Not Found'}))
        self.on('GET', r'/ingest_profiles/active(\?|$)', (404, {'detail': 'Not Found'}))
        self.on('GET', r'/ingest_profiles(\?|$)', (404, {'detail': 'Not Found'}))
        # Label confirmation (#119): /settings reads the VLM scope policy on
        # mount and /audit its report and queue. Default 404s keep the zero-
        # unhandled guarantee; test_label_confirmation.py overrides them.
        self.on('GET', r'/vlm/policy(\?|$)', (404, {'detail': 'Not Found'}))
        # Next steps and Settings read the project's active VLM; a failed read keeps the default.
        self.on('GET', r'/vlm/endpoints/active(\?|$)', (404, {'detail': 'Not Found'}))
        self.on('GET', r'/audit/(report|queue)(\?|$)', (404, {'detail': 'Not Found'}))
        # The dashboard's Data quality card reads the readiness checklist; its error state shows.
        self.on('GET', r'/quality/readiness(\?|$)', (404, {'detail': 'Not Found'}))
        self.on('GET', r'/near_duplicates/status(\?|$)', (404, {'detail': 'Not Found'}))
        # The export page's training-set section reads the detector choice; a failed read shows its
        # error state. test_training_set_screen.py overrides it.
        self.on('GET', r'/training_set(\?|$)', (404, {'detail': 'Not Found'}))
        # The project layout reads `GET {prefix}/map` on every page to show the
        # Map link; a failed read hides it. test_map_page.py overrides it.
        self.on('GET', r'/map(\?|$)', (404, {'detail': 'Not Found'}))
        # Library settings read the quarantine and the readable folder tree for their help lines
        # (lane F9b); both are off by default. A test that checks them overrides these.
        self.on(
            'GET',
            r'/library/quarantine(\?|$)',
            library_model('Quarantine', enabled=False, items=[], total=0, refusals=[]),
        )
        self.on('GET', r'/library/storage_tree$', library_model('StorageTree', enabled=False))

        # The search page reads what a sentence means on every search. By default nothing in it is
        # understood, as the route answers a sentence that names nothing of the library: `unsure`, the
        # sentence as typed and the served note. A test that checks chips registers its own.
        self.on('GET', r'/library/search/understand$', self._plain_sentence)

        page.route(f'**{api_prefix}/**', self._dispatch)
        # The core `/models` family sits at the origin root, outside the prefix (`coreApi()` in
        # `src/lib/api.ts`; the edge proxies exactly those paths). It is answered by the same
        # fail-closed table, so a test registers `/models/exports` as it does any other route.
        # Playwright takes a RegExp as the URL pattern and runs the latest matching route first
        # (https://playwright.dev/python/docs/network#modify-requests): this one never meets an
        # app page, for there is no page at the root `/models`.
        page.route(re.compile(r'^https?://[^/]+/models(/[^?]*)?(\?.*)?$'), self._dispatch)

    def on(self, method: str, path_regex: str, handler_or_body: Handler | HandlerResult) -> None:
        self._handlers.append((method.upper(), re.compile(path_regex), handler_or_body))

    @staticmethod
    def _plain_sentence(request: Any, _match: re.Match[str]) -> HandlerResult:
        q = parse_qs(urlparse(request.url).query).get('q', [''])[0]
        return library_model(
            'Understood',
            sentence=q,
            chips=[],
            words=q.strip() or None,
            query=q.strip() or None,
            filter={},
            unsure=True,
            note=UNDERSTOOD_NOTHING_NOTE,
        )

    @staticmethod
    def _pause_state(request: Any, _match: re.Match[str]) -> HandlerResult:
        path = urlparse(request.url).path.rstrip('/')
        slug = path.split('/')[-2]
        return {'project': slug, 'paused': False, 'paused_by': [], 'reason': None}

    def _read_preferences(self, _request: Any, _match: re.Match[str]) -> HandlerResult:
        return library_model('UiPreferences', **self.ui_preferences)

    def _change_preferences(self, request: Any, _match: re.Match[str]) -> HandlerResult:
        for area, keys in (request.post_data_json or {}).items():
            self.ui_preferences[area].update(keys)
        return library_model('UiPreferences', **self.ui_preferences)

    @staticmethod
    def _image(_request: Any, _match: re.Match[str]) -> HandlerResult:
        return (200, TRANSPARENT_GIF, 'image/gif')

    @staticmethod
    def _empty_facets(_request: Any, match: re.Match[str]) -> HandlerResult:
        return (200, cluster_facets(match.group(1)))

    @staticmethod
    def _selection_summary(request: Any, _match: re.Match[str]) -> HandlerResult:
        body = request.post_data_json or {}
        n = len(body.get('crop_ids') or [])
        return (
            200,
            fill(
                'SelectionSummary',
                detections=n,
                images=n,
                clusters=1 if n else 0,
                summary_text=f'{n} detections in {n} images',
            ),
        )

    @staticmethod
    def _card(_request: Any, match: re.Match[str]) -> HandlerResult:
        return (200, cluster_card(match.group(1)))

    @staticmethod
    def _crop(_request: Any, match: re.Match[str]) -> HandlerResult:
        crop_id = match.group(1)
        return (200, make_item(crop_id=crop_id, image_id=f'img-{crop_id}'))

    @staticmethod
    def _crop_history(_request: Any, match: re.Match[str]) -> HandlerResult:
        return (200, {'crop_id': match.group(1), 'entries': []})

    @staticmethod
    def _image_detail(_request: Any, match: re.Match[str]) -> HandlerResult:
        # Minimal-but-valid `{API_PREFIX}/images/{id}` default: no items, so
        # SourceImageOverlay renders the (stubbed) image with zero boxes — a
        # test asserting real box geometry registers its own handler instead.
        return (200, image_detail(match.string.rsplit('/', 1)[-1]))

    def _dispatch(self, route: Any, request: Any) -> None:
        # Every branch below MUST end in a `route.fulfill`/`route.abort` —
        # an exception escaping this method leaves Playwright's route
        # handler thread having never resolved the route, which hangs the
        # browser's request (and therefore the test) forever instead of
        # failing loudly. The try/except is the harness's own fail-closed
        # guarantee, not app behavior under test.
        try:
            path = re.sub(r'^https?://[^/]+', '', request.url).split('?')[0]
            method = request.method
            body: Any = None
            content_type = request.headers.get('content-type', '')
            if ',' in content_type:
                self.bad_content_types.append(f'{method} {path}: {content_type!r}')
                route.fulfill(
                    status=415,
                    content_type='application/json',
                    body=json.dumps(
                        {'detail': f'e2e stub: more than one content-type value: {content_type}'}
                    ),
                )
                return
            if request.post_data:
                try:
                    body = json.loads(request.post_data)
                except (ValueError, TypeError):
                    body = request.post_data
            if method != 'GET':
                self.calls.append((method, path, body))

            for m, pattern, handler in reversed(self._handlers):
                if m != method:
                    continue
                match = pattern.search(path)
                if not match:
                    continue
                self.handled.append((method, path))
                result = handler(request, match) if callable(handler) else handler
                self._fulfill(route, result)
                return

            # Fail closed: no registered handler matched. Record it and
            # answer 501, never a silent 200 — this is the whole point of
            # P1-1.
            self.unhandled.append((method, path))
            route.fulfill(
                status=501,
                content_type='application/json',
                body=json.dumps({'detail': f'e2e stub: unstubbed {method} {path}'}),
            )
        except Exception as exc:
            self.handler_errors.append(f'{request.method} {request.url}: {exc!r}')
            route.fulfill(
                status=500,
                content_type='application/json',
                body=json.dumps({'detail': f'e2e stub handler raised: {exc!r}'}),
            )

    @staticmethod
    def _fulfill(route: Any, result: HandlerResult) -> None:
        status = 200
        content_type = 'application/json'
        body: Any = result
        headers: dict[str, str] = {}
        if isinstance(result, tuple):
            if len(result) == 4:
                status, body, content_type, headers = result
            elif len(result) == 3:
                status, body, content_type_override = result
                if content_type_override:
                    content_type = content_type_override
            elif len(result) == 2:
                status, body = result
        if content_type == 'application/json' or content_type.endswith('+json'):
            body = json.dumps(_with_class_words(body))
        route.fulfill(status=status, headers={**headers, 'content-type': content_type}, body=body)

    def assert_fail_closed(self) -> None:
        assert self.handler_errors == [], f'a stub handler raised: {self.handler_errors}'
        assert self.bad_content_types == [], (
            f'request(s) sent more than one content-type value: {self.bad_content_types}'
        )
        assert self.unhandled == [], f'unhandled request(s) hit the stub: {self.unhandled}'
        assert self.handled or self.expects_no_requests, (
            'no stubbed request was ever hit — an API-prefix change or route '
            'mismatch would otherwise pass silently (see R2 in the test audit)'
        )


@pytest.fixture
def stub(page: Any, request: Any, app_url: str) -> Any:
    assets = serve_app_through_harness(page, app_url)
    s = Stub(page)
    s.app_assets = assets  # type: ignore[attr-defined]
    request.node._e2e_stub = s
    # Every console message (not just `error`-typed ones) — tests match on
    # console.warn output too (e.g. the malformed-annotation-profile
    # warning), same as the original scripts/playwright_*.py behavior.
    console_errors: list[str] = []
    page.on('console', lambda m: console_errors.append(f'{m.type}: {m.text}'))
    page.on('pageerror', lambda e: console_errors.append(f'pageerror: {e}'))
    s.console_errors = console_errors  # type: ignore[attr-defined]
    yield s
    try:
        s.assert_fail_closed()
    except AssertionError:
        # `page` tears down after this fixture; tell it to dump diagnostics.
        request.node._e2e_teardown_failed = True
        raise
