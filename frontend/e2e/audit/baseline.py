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

    # The dashboard and the quality pages (their stub also serves the class registry).
    stub.on('GET', r'/detections/summary(\?|$)', load('test_dashboard_pages').SUMMARY)
    stub.on('GET', r'/quality/readiness(\?|$)', load('test_quality_ready').READINESS)
    load('test_dashboard_stats').serve_dashboard(stub)
    stub.on('GET', r'/quality/readiness(\?|$)', load('test_quality_ready').READINESS)
