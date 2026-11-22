"""The reads every project screen makes, served before a view's own stub.

The harness stub answers a read nobody registered with 501, and gives a few of the shell's reads a
404 on purpose ("a backend without this feature"). That is right for a test about one screen and
wrong for an audit, where a press on the sidebar opens the Dashboard or Settings on the view's stub
and the new screen's reads would all fail. `serve_baseline` serves each of those reads from the
same fixtures the stubbed tests of those screens use (wire models built with `fixtures.contract`),
so a view's own `serve` only adds or overrides what that view is about (a later `stub.on` wins).
"""

from __future__ import annotations

import importlib
import sys
from typing import Any


def _states() -> Any:
    return importlib.import_module('states')


def _tile(route: Any, _request: Any) -> None:
    route.fulfill(
        status=200,
        content_type='image/gif',
        body=_states().load('harness.constants').TRANSPARENT_GIF,
    )


def serve_baseline(stub: Any) -> None:
    """Serve the dashboard, settings, quality, keymap, map and preset reads with valid bodies."""
    load = _states().load

    # Settings: VLM endpoints and policy, region profiles, open vocabulary, prompt packs, presets.
    load('test_vlm_models').serve_registry(stub)
    load('test_region_profiles').serve_profiles(stub)
    load('test_open_vocab').serve_open_vocab(stub)
    load('test_prompt_packs').serve_packs(stub)
    presets = load('test_presets')
    for slug, collection, kind, scope in presets.KINDS:
        presets.serve_kind(stub, slug, collection, kind, scope, {})
    load('test_near_duplicates')._serve(stub)
    stub.on('GET', r'/vlm/policy$', dict(load('test_label_confirmation').POLICY))
    stub.on('GET', r'/scores/coverage(\?|$)', {'coverage': {}})
    stub.on('GET', r'/scores/status(\?|$)', {'status': 'idle'})
    stub.on('GET', r'/datasets/formats(\?|$)', load('test_dataset_import').FORMATS)
    stub.on('GET', r'/region_stage$', load('test_region_stage').stage())

    # The project shell: keymap and the map link.
    stub.on('GET', r'/keymap(\?|$)', load('test_keymap').served_keymap_doc())
    stub.on('GET', r'/map$', load('test_map_view')._meta(''))

    # The workspace's other views (a view tab opens Gallery, Table or Clusters), and the map's tiles,
    # which are plain files, not API calls.
    load('test_gallery_view').serve(stub, [])
    load('test_table_view').serve(stub)
    load('test_a11y_axe').serve_clusters(stub)
    stub.page.route('**/__tiles/**', _tile)

    # Screens a link or a tab opens from anywhere: Train and Export, the label history, the
    # dataset imports and the embedding models; the map's cells.
    load('test_train_gpus').register_train_mount(stub)
    load('test_label_ops').serve(stub)
    load('test_ingest_import_tab')._serve(stub)
    stub.on('GET', r'/embedding/models$', load('test_embedding_spaces_page').MODELS)
    stub.on(
        'GET',
        r'/map/cells(\?|$)',
        (200, load('test_map_view')._cells(), 'application/geo+json'),
    )
    # The table view's own thumbnail handler would replace the harness's picture default.
    stub.on('GET', r'(thumbnail|region_thumbnail|preview|/source)(/|$|\?)', stub._image)

    # The dashboard and the quality pages (their stub also serves the class registry).
    stub.on('GET', r'/detections/summary(\?|$)', load('test_dashboard_pages').SUMMARY)
    stub.on('GET', r'/quality/readiness(\?|$)', load('test_quality_ready').READINESS)
    load('test_dashboard_stats').serve_dashboard(stub)
    stub.on('GET', r'/quality/readiness(\?|$)', load('test_quality_ready').READINESS)


def serve_library_family(stub: Any) -> None:
    """Every library screen's reads, for a view on the library project: a press on its sidebar or on
    a photo opens another screen of the family, which finds its reads served. The view's own
    `serve` goes on top."""
    states = _states()
    load = states.load
    library_dir = str(states.E2E_DIR / 'stubbed' / 'library')
    if library_dir not in sys.path:
        sys.path.insert(0, library_dir)
    data = load('library.stub_data')
    data.serve_library(stub)
    load('collections_stub').serve_collections(stub)
    places = load('library.stub_places_search')
    for serve in (places.serve_places, places.serve_map, places.serve_tracks, places.serve_search):
        serve(stub)
    load('library.viewer_stub').serve_viewer(stub)
    load('library.people_stub').serve_people(stub)
    data.serve_report(stub)
