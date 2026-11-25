"""The live tier's read-only guard lets a POST through only when the generated contract marks
that path ``x-op-read-only`` (a preview or preflight: a read with a structured body); every
other write stays blocked. Decided here on a fixture spec and on the committed contract."""

from __future__ import annotations

from fixtures.read_only_posts import (
    PLAYBACK_START,
    is_allowed_request,
    load_read_only_post_patterns,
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
    }
}
PATTERNS = load_read_only_post_patterns(SPEC)
PREVIEW = '/curation/projects/default/export/yolo/preview'


def test_the_playback_start_pattern_names_that_one_post_and_nothing_near_it() -> None:
    base = '/curation/projects/gate-lib/library/videos/01a2'
    assert PLAYBACK_START.fullmatch(f'{base}/playback')
    for other in ('/file', '/playback/extra', '/trash', ''):
        assert not PLAYBACK_START.fullmatch(f'{base}{other}'), other
    assert not PLAYBACK_START.fullmatch('/curation/projects/gate-lib/library/photos/trash')


def test_a_playback_start_is_blocked_unless_a_test_names_it_as_allowed() -> None:
    path = '/curation/projects/gate-lib/library/videos/01a2/playback'
    assert not is_allowed_request('POST', path, PATTERNS)
    assert is_allowed_request('POST', path, [*PATTERNS, PLAYBACK_START])
    assert not is_allowed_request('PUT', path, [*PATTERNS, PLAYBACK_START])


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
