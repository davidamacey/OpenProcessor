"""Views of the pages the administrator and a project's owner open from the settings area and from an
email: Add a detector (`/admin/models`), Server settings, Remote access, a project's Features, and
the page of an email's "stop these emails" link. Each runs on the stub of the test that checks it
(`stubbed/test_admin_add_detector.py`, `test_admin_server_settings.py`,
`test_account_sharing_screens.py`) or on a served answer built here from the contract's shape.
`build()` is called by `states.all_views()`; it imports `states` at call time because `states`
imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


ERROR = '[data-testid=error-state]'
UNSUBSCRIBE_TOKEN = 'tok-unsub'

FEATURES = {
    'scores': 'off',
    'semantic_search': True,
    'viz_projection': False,
    'select_diverse': False,
    'generic_terms': [],
    'non_object_terms': [],
    'probe_actionable_min_confidence': 0.5,
    'revision': 0,
    'stored': False,
    'settings': [
        {'field': 'scores', 'label': 'Item scores', 'help': 'Whether items get a score.'},
        {'field': 'semantic_search', 'label': 'Search by meaning', 'help': 'Words find items.'},
        {'field': 'viz_projection', 'label': 'Vector map', 'help': 'Draw items on a map.'},
        {'field': 'select_diverse', 'label': 'Diverse picks', 'help': 'Spread a selection.'},
        {'field': 'generic_terms', 'label': 'Generic names', 'help': 'Names flagged.'},
        {'field': 'non_object_terms', 'label': 'Not objects', 'help': 'Names that are not things.'},
        {
            'field': 'probe_actionable_min_confidence',
            'label': 'Probe confidence',
            'help': 'The lowest confidence the probe acts on.',
        },
    ],
    'options': {
        'scores': [
            {'value': 'off', 'label': 'Off'},
            {'value': 'shadow', 'label': 'Shadow'},
            {'value': 'on', 'label': 'On'},
        ],
        'probe_actionable_min_confidence': {'minimum': 0, 'maximum': 1, 'default': 0.5},
        'max_terms': 200,
        'max_term_length': 64,
    },
}


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    detector = load('test_admin_add_detector')
    server = load('test_admin_server_settings')
    sharing = load('test_account_sharing_screens')
    wire = load('fixtures.wire')
    running = load('library.running_stub')

    def held(serve: Callable[[Any], None], reads: str, *, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            serve(stub)
            running.hold_reads(stub, reads, fail=fail)

        return run

    def held_states(
        serve: Callable[[Any], None], reads: str, loading: str, failed: str = ERROR
    ) -> tuple[Any, ...]:
        return (
            State('loading', held(serve, reads, fail=False), loading),
            State('failed', held(serve, reads, fail=True), failed, expects_failures=True),
        )

    # -- Add a detector --------------------------------------------------------------------

    def detectors(stub: Any) -> None:
        detector._serve(stub, detector._task())

    def models_unreadable(stub: Any) -> None:
        detector._serve(stub, detector._task())
        stub.on('GET', r'/models/$', (500, {'detail': 'The models could not be read.'}))

    def uploads_off(stub: Any) -> None:
        detector._serve(stub, detector._task())
        stub.on(
            'GET',
            r'/system/capabilities$',
            wire.library_model(
                'SystemCapabilities',
                features=[
                    wire.library_model(
                        'CapabilityFeature',
                        name='model_upload',
                        label='Model upload',
                        available=False,
                        reason='tier_off',
                        words='Adding a detector is off on this installation.',
                    )
                ],
            ),
        )

    detector_states = (
        State('full', detectors, '[data-testid=model-row-plates]'),
        State('uploads-off', uploads_off, '[data-testid=detector-off]'),
        State('failed', models_unreadable, ERROR, expects_failures=True),
    )

    # -- Server settings -------------------------------------------------------------------

    def settings(stub: Any) -> None:
        server._serve(stub)

    settings_states = (
        State('full', settings, '[data-testid=server-settings]'),
        *held_states(settings, r'/admin/settings$', '[data-testid=server-settings-loading]'),
    )

    # -- Remote access ---------------------------------------------------------------------

    def remote(stub: Any) -> None:
        sharing.serve(stub)

    remote_states = (
        State('full', remote, '[data-testid=remote-summary]'),
        *held_states(remote, r'/server/remote_access$', '[data-testid=remote-loading]'),
    )

    # -- A project's Features --------------------------------------------------------------

    def features(stub: Any) -> None:
        stub.on('GET', r'/settings/features$', FEATURES)

    features_states = (
        State('full', features, '[data-testid=features-form]'),
        *held_states(features, r'/settings/features$', '[data-testid=features-loading]'),
    )

    # -- The page of an email's "stop these emails" link -----------------------------------

    def unsubscribe(stub: Any) -> None:
        stub.on(
            'GET',
            rf'/notifications/unsubscribe/{UNSUBSCRIBE_TOKEN}$',
            wire.library_model('UnsubscribeView'),
        )

    def refused(stub: Any) -> None:
        stub.on(
            'GET',
            rf'/notifications/unsubscribe/{UNSUBSCRIBE_TOKEN}$',
            (404, {'detail': 'This link is not valid.'}),
        )

    unsubscribe_states = (
        State('full', unsubscribe, '[data-testid=unsubscribe-confirm]'),
        State('refused', refused, '[data-testid=unsubscribe-refused]', refusals=(404,)),
        *held_states(
            unsubscribe,
            rf'/notifications/unsubscribe/{UNSUBSCRIBE_TOKEN}$',
            '[role=status][aria-label=Loading]',
        ),
    )

    return [
        View('admin-models', '/admin/models', detector_states),
        View('admin-settings', '/admin/settings', settings_states),
        View('admin-remote-access', '/admin/remote-access', remote_states),
        View('project-features', '/p/default/settings/features', features_states),
        View('unsubscribe', f'/unsubscribe/{UNSUBSCRIBE_TOKEN}', unsubscribe_states),
    ]
