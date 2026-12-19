"""The live tier's read-only guard lets a POST through only when the generated contract marks
that path ``x-op-read-only`` (a preview or preflight: a read with a structured body); every
other write stays blocked. Decided here on a fixture spec and on the committed contract."""

from __future__ import annotations

from fixtures.read_only_posts import (
    is_allowed_request,
    is_telemetry_request,
    load_read_only_post_patterns,
    load_telemetry_post_patterns,
    load_visitor_session_post_patterns,
)


SPEC = {
    'paths': {
        '/curation/projects/{project}/export/yolo/preview': {
            'post': {'x-op-read-only': True},
        },
        '/curation/projects/{project}/export/yolo': {'post': {}},
        '/curation/projects/{project}/train/preflight': {'post': {'x-op-read-only': False}},
        '/curation/projects/{project}/keymap': {
            'get': {'x-op-read-only': True},
            'put': {'x-op-read-only': True},
        },
        '/curation/projects/combine/{job_id}/cancel': {'post': {'x-op-read-only': True}},
        '/curation/projects/{project}/library/photos/viewed': {'post': {'x-op-telemetry': True}},
        '/curation/projects/{project}/library/photos/hide': {'post': {'x-op-telemetry': False}},
        '/curation/projects/{project}/library/photos/trash': {'put': {'x-op-telemetry': True}},
    }
}
PATTERNS = load_read_only_post_patterns(SPEC)
PREVIEW = '/curation/projects/default/export/yolo/preview'


def test_a_video_pages_playback_start_is_blocked_like_every_other_write() -> None:
    path = '/curation/projects/gate-lib/library/videos/01a2/playback'
    assert not is_allowed_request('POST', path, PATTERNS)
    assert not is_allowed_request('POST', path, load_read_only_post_patterns())


def test_a_flagged_post_passes_and_the_unflagged_post_beside_it_is_blocked() -> None:
    assert is_allowed_request('POST', PREVIEW, PATTERNS)
    assert not is_allowed_request('POST', '/curation/projects/default/export/yolo', PATTERNS)


def test_a_false_flag_does_not_allow() -> None:
    assert not is_allowed_request('POST', '/curation/projects/default/train/preflight', PATTERNS)


def test_the_flag_allows_post_only() -> None:
    for method in ('PUT', 'PATCH', 'DELETE'):
        assert not is_allowed_request(method, PREVIEW, PATTERNS)
    assert not is_allowed_request('PUT', '/curation/projects/default/keymap', PATTERNS)


def test_get_and_head_always_pass() -> None:
    assert is_allowed_request('GET', '/curation/projects/default/anything', PATTERNS)
    assert is_allowed_request('HEAD', '/curation/projects/default/anything', PATTERNS)


def test_a_path_template_matches_one_segment_and_the_whole_path() -> None:
    assert is_allowed_request('POST', '/curation/projects/combine/j-1/cancel', PATTERNS)
    assert not is_allowed_request('POST', '/curation/projects/combine/a/b/cancel', PATTERNS)
    assert not is_allowed_request('POST', PREVIEW + '/extra', PATTERNS)
    assert not is_allowed_request('POST', '/other' + PREVIEW, PATTERNS)


def test_the_committed_contract_allows_the_previews_and_blocks_the_writes() -> None:
    patterns = load_read_only_post_patterns()
    base = '/curation/projects/default'
    assert is_allowed_request('POST', f'{base}/export/yolo/preview', patterns)
    assert is_allowed_request('POST', f'{base}/train/preflight', patterns)
    assert is_allowed_request('POST', '/curation/projects/combine/preview', patterns)
    for write in ('/export/yolo', '/train/start', '/ingest/bulk', '/classes', '/crops/move'):
        assert not is_allowed_request('POST', f'{base}{write}', patterns), write


BEACON = '/curation/projects/gate-lib/library/photos/viewed'
BEACONS = load_telemetry_post_patterns(SPEC)


def test_a_telemetry_marked_post_is_a_beacon_not_an_allowed_request() -> None:
    assert is_telemetry_request('POST', BEACON, BEACONS)
    assert not is_allowed_request('POST', BEACON, PATTERNS)


def test_only_a_true_post_flag_makes_a_beacon() -> None:
    base = '/curation/projects/gate-lib/library/photos'
    assert not is_telemetry_request('POST', f'{base}/hide', BEACONS)
    assert not is_telemetry_request('PUT', f'{base}/trash', BEACONS)
    assert not is_telemetry_request('GET', BEACON, BEACONS)
    assert not is_telemetry_request('POST', f'{base}/viewed/extra', BEACONS)
    assert not is_telemetry_request('DELETE', BEACON, BEACONS)


def test_the_committed_contract_marks_the_view_beacon_and_nothing_else_a_write() -> None:
    beacons = load_telemetry_post_patterns()
    base = '/curation/projects/default'
    assert is_telemetry_request('POST', f'{base}/library/photos/viewed', beacons)
    for write in ('/library/photos/trash', '/library/photos/restore', '/export/yolo', '/classes'):
        assert not is_telemetry_request('POST', f'{base}{write}', beacons), write


def test_the_committed_contract_lets_the_share_handshake_through_and_no_other_share_write() -> None:
    handshakes = load_visitor_session_post_patterns()
    assert is_allowed_request('POST', '/curation/s/open', handshakes)
    for write in ('/curation/s/01a2/password', '/curation/s/01a2/zip', '/curation/s/open/extra'):
        assert not is_allowed_request('POST', write, handshakes), write
    assert not is_allowed_request('POST', '/curation/s/open', load_read_only_post_patterns())
