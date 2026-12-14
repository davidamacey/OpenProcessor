"""The Immich comparison tools (``scripts/bench/immich_compare/``): arguments, the Immich version check,
the row of one timed block against an in-process stub of our routes (no stack, no database, no GPU), and the
rule that no machine-specific value is written in them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts.bench.immich_compare import cmpkit, immich_cmp, op_cmp, summarize


TOOLS = Path(__file__).resolve().parents[2] / 'scripts' / 'bench' / 'immich_compare'
N = 50
GPU = 'GPU-00000000-0000-0000-0000-000000000000'


def test_no_machine_specific_value_is_written_in_the_tools() -> None:
    absolute = re.compile(r'(?<![\w.])/(?:mnt|home|Users|root)/')
    gpu_uuid = re.compile(r'GPU-[0-9a-f]{8}-[0-9a-f]{4}-')
    for path in TOOLS.glob('*.py'):
        text = path.read_text(encoding='utf-8')
        assert not absolute.search(text.replace('/mnt/bench/', '')), path.name
        assert not gpu_uuid.search(text.replace(GPU[:13], '')), path.name


def test_locations_come_from_the_command_line_or_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in (cmpkit.ENV_DATA_ROOT, cmpkit.ENV_REPORT_DIR, cmpkit.ENV_WORK_DIR):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match='--report-dir is required'):
        cmpkit.location(None, '--report-dir')
    assert cmpkit.location(tmp_path, '--report-dir') == tmp_path.resolve()
    sets = cmpkit.set_dirs(tmp_path, tmp_path / 'work')
    assert sets['s1'] == tmp_path / 'op-bench-v1/images/coco'
    assert sets['shake50'] == tmp_path / 'work' / 'shake50'
    assert sets['pre300'] == sets['s2']
    assert sets['setp'] == tmp_path / 'set_p'


def test_op_cmp_takes_the_processing_choice_the_encoder_and_the_pass() -> None:
    argv = [
        'run', '--base-url', 'http://stub', '--key-file', 'k', '--compose-project', 'p', '--gpu', GPU,
        '--cpus', '0-3', '--allow-gpu-pid', '123', '--engine-metrics', 'http://stub/metrics',
        '--engine-container', 'e', '--set', 's1', '--folder', '/data/s1', '--label', 'l',
        '--run-tag', 't', '--preset', 'photo_library', '--encoder', 'mobileclip',
        '--engine-pass', 'attribution',
    ]  # fmt: skip
    args = op_cmp.build_parser().parse_args(argv)
    assert (args.preset, args.encoder, args.engine_pass) == (
        'photo_library',
        'mobileclip',
        'attribution',
    )
    assert args.allow_gpu_pid == ['123']
    assert args.cpus == '0-3'
    assert args.stages_on is None
    custom = op_cmp.build_parser().parse_args([*argv[:-6], '--stages-on', 'embed_frame,faces'])
    assert custom.stages_on == ['embed_frame', 'faces']
    with pytest.raises(SystemExit):  # the engine, its metrics and the GPU are never guessed
        op_cmp.build_parser().parse_args(['run', '--base-url', 'u', '--key-file', 'k'])


def test_immich_cmp_asks_for_the_release_the_matched_settings_and_the_label() -> None:
    args = immich_cmp.build_parser().parse_args([
        '--immich-tag', 'v4.0.0-rc.1', '--prerelease-cell', 'run', '--set', 's1', '--label', 'l', '--run-tag', 't',
        '--gpu', GPU, '--cpus', '0-3', '--clip-model', 'ViT-B-32__openai', '--face-min-score', '0.5',
    ])  # fmt: skip
    assert args.immich_tag == 'v4.0.0-rc.1'
    assert args.prerelease_cell
    assert args.face_min_score == 0.5
    assert args.clip_model == 'ViT-B-32__openai'


def _version(major: int, minor: int, patch: int, prerelease: int | None = None) -> dict[str, Any]:
    return {
        'major': major,
        'minor': minor,
        'patch': patch,
        'prerelease': prerelease,
        'featureLevel': 1,
    }


def test_the_running_version_is_the_servers_own_numbers() -> None:
    assert cmpkit.version_label(_version(3, 4, 2)) == 'v3.4.2'
    assert cmpkit.version_label(_version(4, 0, 0, 1)) == 'v4.0.0-prerelease.1'
    assert cmpkit.is_latest_stable('v3.4.2', _version(3, 4, 2))
    assert not cmpkit.is_latest_stable('v3.4.2', _version(3, 4, 1))
    assert not cmpkit.is_latest_stable(
        'v4.0.0', _version(4, 0, 0, 1)
    )  # a pre-release is never stable


def _facts(latest: str, running: dict[str, Any]) -> dict[str, Any]:
    return {
        'immich_latest_stable': latest, 'immich_running': cmpkit.version_label(running),
        'immich_running_raw': running, 'immich_is_latest_stable': cmpkit.is_latest_stable(latest, running),
    }  # fmt: skip


def test_a_headline_cell_is_refused_unless_the_server_is_the_latest_stable_release() -> None:
    assert immich_cmp.version_refusal(_facts('v3.4.2', _version(3, 4, 2)), False) is None
    old = immich_cmp.version_refusal(_facts('v3.5.0', _version(3, 4, 2)), False)
    assert old
    assert 'v3.4.2' in old
    assert 'v3.5.0' in old
    pre = immich_cmp.version_refusal(_facts('v3.4.2', _version(4, 0, 0, 1)), False)
    assert pre
    assert 'latest stable' in pre


def test_the_pre_release_cell_is_exempt_but_needs_a_pre_release_server() -> None:
    assert immich_cmp.version_refusal(_facts('v3.4.2', _version(4, 0, 0, 1)), True) is None
    wrong = immich_cmp.version_refusal(_facts('v3.4.2', _version(3, 4, 2)), True)
    assert wrong
    assert 'pre-release' in wrong


def test_version_check_exits_3_when_the_tool_is_not_set_to_the_latest_stable_tag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cmpkit, 'immich_latest_stable', lambda: 'v3.5.0')
    monkeypatch.setattr(
        cmpkit, 'immich_recent_releases', lambda limit=5: 'v3.5.0\tLatest\nv3.4.2\n'
    )
    behind = immich_cmp.build_parser().parse_args(['--immich-tag', 'v3.4.2', 'version-check'])
    assert immich_cmp.version_check(behind) == cmpkit.REFUSED_EXIT == 3
    printed = json.loads(capsys.readouterr().out)
    assert printed['immich_latest_stable'] == 'v3.5.0'
    assert printed['immich_tag'] == 'v3.4.2'
    current = immich_cmp.build_parser().parse_args(['--immich-tag', 'v3.5.0', 'version-check'])
    assert immich_cmp.version_check(current) == 0
    rc = immich_cmp.build_parser().parse_args(
        ['--immich-tag', 'v4.0.0-rc.1', '--prerelease-cell', 'version-check']
    )
    assert immich_cmp.version_check(rc) == 0


def test_the_engine_metrics_text_is_read_with_the_prometheus_parser() -> None:
    text = (
        '# TYPE op_frame_engine_plan_photos counter\n'
        'op_frame_engine_plan_photos_total{plan="detect+embed_frame"} 3.0\n'
        'op_frame_engine_plan_photos_created{plan="detect+embed_frame"} 1.7e9\n'
        '# TYPE other gauge\nother 1.0\n# EOF\n'
    )
    got = cmpkit.scrape_text(text, 'op_frame_engine_')
    assert got == {'op_frame_engine_plan_photos_total{plan="detect+embed_frame"}': 3.0}
    key = next(iter(got))
    assert cmpkit.parse_series_key(key) == (
        'op_frame_engine_plan_photos_total',
        {'plan': 'detect+embed_frame'},
    )


# The routes of our API as the stub answers them: a call order and bodies the real contract defines.
CALLS: list[str] = []
STAGES_ON = {
    'detect': False, 'region': False, 'embed_crops': False, 'embed_frame': True, 'faces': True, 'ocr': True,
    'near_duplicates': True, 'signals': False, 'clustering': False, 'previews': True,
}  # fmt: skip


def _run_body(status: str, done: int) -> dict[str, Any]:
    return {
        'project': 'p', 'run_id': 'run-1', 'status': status, 'stage_s': {'read': 0.1},
        'progress': {
            'discovered': N, 'discovery_complete': True, 'skipped': 0, 'ingested': done, 'duplicates': 0,
            'failed': 0, 'processed': done, 'in_flight': 0 if done == N else 8, 'waiting': 0,
            'n_embedded': done,
        },
    }  # fmt: skip


Reply = tuple[int, dict[str, Any]]


def _setup_routes(request: httpx.Request, body: dict[str, Any]) -> Reply | None:
    """The project, processing and encoder routes."""
    path = request.url.path
    if request.method == 'POST' and path == '/curation/projects':
        assert body['kind'] == 'library'
        assert request.headers.get('idempotency-key')
        return 202, {'project': {'slug': body['slug'], 'status': 'building'}}
    if request.method == 'GET' and path.count('/') == 3 and path.startswith('/curation/projects/'):
        return 200, {'slug': path.rsplit('/', 1)[1], 'status': 'active'}
    if path.endswith('/processing'):
        if request.method == 'GET':
            return 200, {'revision': 3, 'preset': 'full'}
        assert body == {'preset': 'photo_library', 'expected_revision': 3}, body
        return 200, {'revision': 4, 'preset': 'photo_library', 'stages': STAGES_ON}
    if path.endswith('/library/encoder'):
        if request.method == 'GET':
            return 200, {'encoder': 'pe', 'revision': 5, 'label': 'PE'}
        assert body == {'encoder': 'mobileclip', 'expected_revision': 5}, body
        return 200, {'encoder': 'mobileclip', 'revision': 6, 'label': 'MobileCLIP'}
    return None


def _ingest_routes(
    request: httpx.Request, body: dict[str, Any], state: dict[str, int]
) -> Reply | None:
    """The bulk run's routes."""
    path = request.url.path
    if request.method == 'POST' and path.endswith('/ingest/bulk'):
        assert body == {'folder': '/data/s1', 'concurrency': 1, 'batch_size': 8}, body
        return 202, _run_body('queued', 0)
    if '/ingest/bulk/' in path:
        state['polls'] += 1
        done = min(N, state['polls'] * 20)
        return 200, _run_body('completed' if done == N else 'running', done)
    if path.endswith('/ingest/status'):
        return 200, {'total': N}
    return None


def _stub(state: dict[str, int]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        CALLS.append(f'{request.method} {request.url.path}')
        assert request.headers['authorization'] == 'Bearer stub-key'
        body: dict[str, Any] = json.loads(request.content) if request.content else {}
        status, payload = (
            _setup_routes(request, body)
            or _ingest_routes(request, body, state)
            or (404, {'detail': request.url.path})
        )
        return httpx.Response(status, json=payload)

    return httpx.MockTransport(handler)


class _Sampler:
    def __init__(self, *_a: Any, **_k: Any) -> None:
        pass

    def start(self) -> _Sampler:
        return self

    def stop(self) -> None:
        pass

    def summary(self, _t0: float, _t1: float) -> dict[str, Any]:
        return {'cpu_cores_mean': 1.0}


class _Logs:
    stdout = ' WARN one\n'
    stderr = ''


def _timed_args(tmp_path: Path, key: Path, extra: list[str]) -> Any:
    (tmp_path / 'data' / 'op-bench-v1' / 'images' / 'coco').mkdir(parents=True)
    for i in range(N):
        (tmp_path / 'data' / 'op-bench-v1' / 'images' / 'coco' / f'{i}.jpg').write_bytes(b'x')
    return op_cmp.build_parser().parse_args([
        'run', '--base-url', 'http://stub', '--key-file', str(key), '--compose-project', 'no-such-project',
        '--pg-container', 'none', '--gpu', GPU, '--cpus', '0-3', '--engine-metrics', 'http://stub/metrics',
        '--engine-container', 'engine', '--set', 's1', '--folder', '/data/s1', '--label', 'cell',
        '--run-tag', 'dry1', '--concurrency', '1', '--batch-size', '8', '--period', '0.01', '--timeout', '60',
        '--data-root', str(tmp_path / 'data'), '--report-dir', str(tmp_path / 'report'), *extra,
    ])  # fmt: skip


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    CALLS.clear()
    state = {'polls': 0}
    transport = _stub(state)
    monkeypatch.setattr(
        op_cmp, 'http_client',
        lambda base, _key: httpx.Client(base_url=base, transport=transport, headers={'Authorization': 'Bearer stub-key'}),
    )  # fmt: skip

    def counts(_db: str, _slug: str) -> dict[str, int]:
        open_jobs = 1 if state['polls'] < 6 else 0
        return {'photos': min(N, state['polls'] * 20), 'near_dup_pending': 0, 'jobs_open_near_dup': open_jobs,
                'ledger_ocr_pending': 0, 'faces': 3}  # fmt: skip

    scrapes = iter([
        {'op_frame_engine_stage_seconds_total{stage="decode"}': 1.0},
        {'op_frame_engine_stage_seconds_total{stage="decode"}': 3.5,
         'op_frame_engine_plan_photos_total{plan="embed_frame+faces+face_embed+ocr"}': 50.0},
    ])  # fmt: skip
    monkeypatch.setattr(op_cmp, 'db_counts', counts)
    monkeypatch.setattr(op_cmp, 'engine_metrics', lambda _url: next(scrapes))
    monkeypatch.setattr(cmpkit, 'Sampler', _Sampler)
    monkeypatch.setattr(cmpkit.subprocess, 'run', lambda *_a, **_k: _Logs())
    monkeypatch.setattr(cmpkit, 'gate_with_wait', lambda _a, _p: {'gate': {'refused': []}})
    monkeypatch.setattr(cmpkit, 'gate_record', lambda *_a, **_k: {'gpu': {}})
    key = tmp_path / 'key'
    key.write_text('stub-key\n')
    return key


def test_one_block_sets_the_choice_before_the_ingest_and_the_row_records_what_was_served(
    stubbed: Path, tmp_path: Path
) -> None:
    args = _timed_args(
        tmp_path,
        stubbed,
        ['--preset', 'photo_library', '--encoder', 'mobileclip', '--engine-pass', 'attribution'],
    )
    code, row = op_cmp.timed_block(args)
    assert code == 0
    assert row['status'] == 'complete'
    order = [c for c in CALLS if 'processing' in c or 'encoder' in c or c.endswith('/ingest/bulk')]
    assert order == [
        'GET /curation/projects/cmp-s1-dry1/processing', 'PUT /curation/projects/cmp-s1-dry1/processing',
        'GET /curation/projects/cmp-s1-dry1/library/encoder', 'PUT /curation/projects/cmp-s1-dry1/library/encoder',
        'POST /curation/projects/cmp-s1-dry1/ingest/bulk',
    ]  # fmt: skip
    assert row['processing_preset'] == 'photo_library'
    assert row['processing_stages'] == STAGES_ON
    assert row['encoder'] == 'mobileclip'
    assert row['encoder_label'] == 'MobileCLIP'
    assert row['engine_pass'] == 'attribution'
    assert row['preset_asked'] == 'photo_library'
    delta = row['engine']['counter_delta']
    assert delta['op_frame_engine_stage_seconds_total{stage="decode"}'] == 2.5
    assert (
        delta['op_frame_engine_plan_photos_total{plan="embed_frame+faces+face_embed+ocr"}'] == 50.0
    )
    assert row['engine']['warn_lines'] == 1
    assert row['t1_searchable_s'] is not None
    assert row['t2_full_s'] >= row['t1_searchable_s']
    written = [
        json.loads(x)
        for x in (tmp_path / 'report' / 'runs' / 'rows.jsonl').read_text().splitlines()
    ]
    assert written[-1]['run_tag'] == 'dry1'


def test_a_block_with_no_choice_asked_leaves_the_project_default_and_says_so(
    stubbed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _timed_args(tmp_path, stubbed, [])
    monkeypatch.setattr(
        op_cmp, 'choose_encoder', lambda *_a, **_k: {'encoder': 'pe', 'label': 'PE'}
    )
    code, row = op_cmp.timed_block(args)
    assert code == 0
    assert row['processing_preset'] is None
    assert row['processing_stages'] is None
    assert not any('processing' in c for c in CALLS)


def test_a_refused_gate_writes_a_refused_row_and_exits_3(
    stubbed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cmpkit, 'gate_with_wait', lambda _a, _p: {'gate': {'refused': ['CPUs busy']}}
    )
    code, row = op_cmp.timed_block(_timed_args(tmp_path, stubbed, []))
    assert code == 3
    assert row['status'] == 'refused'
    assert CALLS == []  # nothing was created before the gate passed


def test_two_processing_choices_at_once_are_refused() -> None:
    with pytest.raises(SystemExit, match='not both'):
        op_cmp.choose_processing(httpx.Client(), '/x', 'full', ['detect'])


def test_the_summary_names_the_setup_of_each_row() -> None:
    assert summarize.setup_label(
        {'app': 'immich', 'immich_running': 'v3.4.2', 'ml_models': {'clip': 'ViT-B-32__openai'}}
    ) == ('v3.4.2 clip=ViT-B-32__openai')
    assert summarize.setup_label(
        {'app': 'openprocessor', 'processing_preset': 'photo_library', 'encoder': 'pe'}
    ) == ('photo_library / pe')
    assert summarize.setup_label({'app': 'openprocessor'}) == 'default / -'


def _complete(version: str, tag: str, t2: float) -> dict[str, Any]:
    return {
        'app': 'openprocessor', 'set': 's1', 'label': 'default', 'status': 'complete',
        'version': version, 'run_tag': tag, 't1_searchable_s': t2 - 50, 't2_full_s': t2,
    }  # fmt: skip


def test_a_cell_never_folds_two_builds_into_one_median() -> None:
    """Round 1 (image 0.7.0w10, 1,121 s) and round 2 (0.7.0w16 rust, 278 s) share app, set and label; one
    median over both is no measurement of either."""
    rows = [
        _complete('v0.8 int/v080 (0.7.0w10)', 'w10-r1', 1121.0),
        _complete('v0.8.0-cmp 0.7.0w16 rust', 'w16-r1', 277.0),
        _complete('v0.8.0-cmp 0.7.0w16 rust', 'w16-r2', 279.0),
        _complete('v0.8.0-cmp 0.7.0w16 rust', 'w16-r3', 280.0),
    ]
    table = summarize.cells(rows)
    body = [line for line in table[2:] if line.startswith('|')]
    assert len(body) == 2
    old = next(line for line in body if 'w10-r1' in line)
    new = next(line for line in body if 'w16-r1' in line)
    assert '1121.0 (1121.0-1121.0)' in old
    assert '279.0 (277.0-280.0)' in new
    assert 'v0.8.0-cmp 0.7.0w16 rust' in new
    assert 'w10' not in new


def test_a_comparison_project_slug_fits_the_api_limit_for_every_stage_cost_tag() -> None:
    """The API refuses a slug over ``PROJECT_SLUG_MAX_LEN`` with 422; the stage-cost tags are long."""
    from scripts.bench import stage_cost
    from src.config.projects import PROJECT_SLUG_MAX_LEN, is_valid_slug

    slugs = {}
    for name in stage_cost.cells():
        for pass_name in ('attribution', 'throughput'):
            for repeat in (1, 2, 3):
                tag = f'sc-{name}-{pass_name[:4]}-r{repeat}'
                slug = op_cmp.project_slug(None, 's1', tag)
                assert is_valid_slug(slug), (tag, slug)
                assert len(slug) <= PROJECT_SLUG_MAX_LEN
                slugs[tag] = slug
    assert len(set(slugs.values())) == len(slugs)  # two tags never share a project


def test_a_short_tag_keeps_its_readable_slug_and_a_slug_is_stable() -> None:
    assert op_cmp.project_slug(None, 's1', 'W16_R1') == 'cmp-s1-w16-r1'
    long_tag = 'sc-detect_cluster_label-attr-r1'
    assert op_cmp.project_slug(None, 's1', long_tag) == op_cmp.project_slug(None, 's1', long_tag)


def test_a_project_named_on_the_command_line_that_is_too_long_is_refused_before_the_call() -> None:
    assert op_cmp.project_slug('my-own-project', 's1', 't') == 'my-own-project'
    with pytest.raises(SystemExit, match='32'):
        op_cmp.project_slug('x' * 33, 's1', 't')


def test_a_stalled_run_names_the_stage_and_the_count_that_stay_open() -> None:
    counts = {
        'photos': 500,
        'ledger_face_grouping_pending': 500,
        'ledger_face_detector_pending': 0,
        'ledger_text_reader_done': 500,
        'jobs_open_near_dup_score': 1,
        'near_dup_pending': 12,
    }
    assert op_cmp.open_work(counts) == {
        'ledger:face_grouping': 500,
        'job:near_dup_score': 1,
        'near_dup_marks': 12,
    }
    assert op_cmp.stalled_sentence(op_cmp.open_work(counts)) == (
        'the run ended but 1 near_dup_score job(s) are open; 500 photos still wait on face_grouping; '
        '12 near-duplicate marks are pending'
    )


def test_an_idle_project_has_no_open_work() -> None:
    assert (
        op_cmp.open_work({'photos': 3, 'ledger_face_grouping_skipped': 3, 'near_dup_pending': 0})
        == {}
    )


def test_the_private_set_is_a_declared_set_of_both_tools() -> None:
    assert 'setp' in cmpkit.SET_NAMES
    for build in (immich_cmp.build_parser, op_cmp.build_parser):
        parsed = build().parse_args(
            ['run', '--set', 'setp', '--label', 'l', '--run-tag', 't', '--gpu', GPU, '--cpus', '0-3']
            + (
                ['--base-url', 'http://stub', '--key-file', 'k', '--compose-project', 'p',
                 '--engine-metrics', 'http://stub/metrics', '--engine-container', 'e', '--folder', '/d']
                if build is op_cmp.build_parser
                else []
            )
        )  # fmt: skip
        assert parsed.set == 'setp'
