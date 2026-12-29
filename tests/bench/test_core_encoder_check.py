"""core_encoder_check: truth parsing, precision at 10, the run checks and the switch sequence."""

from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import core_encoder_check as cec


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


def _coco(tmp_path: Path) -> Path:
    """25 photos with a cat, 25 with a dog (5 of them also a cat), 3 with a cow, one crowd box."""
    cats = [{'id': 1, 'name': 'cat'}, {'id': 2, 'name': 'dog'}, {'id': 3, 'name': 'cow'}]
    images: list[dict[str, Any]] = []
    anns: list[dict[str, Any]] = []

    def add(name: str, *category_ids: int) -> None:
        iid = len(images) + 1
        images.append({'id': iid, 'file_name': f'images/{name}', 'width': 10, 'height': 10})
        anns.extend(
            {
                'id': len(anns) + k,
                'image_id': iid,
                'category_id': c,
                'bbox': [0, 0, 1, 1],
                'iscrowd': 0,
            }
            for k, c in enumerate(category_ids)
        )

    for i in range(25):
        add(f'cat{i}.jpg', 1)
    for i in range(20):
        add(f'dog{i}.jpg', 2)
    for i in range(5):
        add(f'both{i}.jpg', 1, 2)
    for i in range(3):
        add(f'cow{i}.jpg', 3)
    anns.append({'id': 999, 'image_id': 1, 'category_id': 3, 'bbox': [0, 0, 1, 1], 'iscrowd': 1})
    path = tmp_path / 'coco_gt.json'
    path.write_text(json.dumps({'images': images, 'annotations': anns, 'categories': cats}))
    return path


def test_truth_keeps_file_names_and_ignores_crowd_boxes(tmp_path: Path) -> None:
    truth = cec.load_truth(_coco(tmp_path))
    assert truth['cat0.jpg'] == {'cat'}
    assert truth['both0.jpg'] == {'cat', 'dog'}
    assert len(truth) == 53


def test_only_categories_with_twenty_photos_are_queried(tmp_path: Path) -> None:
    truth = cec.load_truth(_coco(tmp_path))
    assert cec.eligible_categories(truth) == ['cat', 'dog']  # cow has 3 photos


def test_precision_at_ten_counts_the_first_ten_and_basenames() -> None:
    relevant = {'a.jpg', 'b.jpg', 'c.jpg'}
    returned = ['x/a.jpg', 'b.jpg', 'z.jpg', *[f'q{i}.jpg' for i in range(7)], 'c.jpg']
    assert cec.precision_at_k(returned, relevant) == pytest.approx(2 / 10)  # c is rank 11
    assert cec.precision_at_k(['a.jpg', 'z.jpg'], relevant) == 0.5
    assert cec.precision_at_k([], relevant) == 0.0


def test_mean_precision_asks_one_query_per_eligible_category(tmp_path: Path) -> None:
    truth = cec.load_truth(_coco(tmp_path))
    asked: list[str] = []

    def search(query: str) -> list[str]:
        asked.append(query)
        return [f'cat{i}.jpg' for i in range(10)] if 'cat' in query else ['cow0.jpg'] * 10

    mean, per = cec.mean_precision(search, truth)
    assert asked == ['a photo of a cat', 'a photo of a dog']
    assert per == {'cat': 1.0, 'dog': 0.0}
    assert mean == 0.5


def _api(models: dict[str, Any], status: int = 200) -> httpx.Client:
    return httpx.Client(
        base_url='http://fake',
        transport=httpx.MockTransport(lambda _r: httpx.Response(status, json={'models': models})),
    )


def _result(**over: Any) -> dict[str, Any]:
    base = {'image_width': 512, 'text_width': 512, 'image_encoder': 'm_v1', 'text_encoder': 'm_v1'}
    return {**base, **over}


def test_run_refuses_to_measure_when_another_encoder_is_served() -> None:
    cec.require_served_encoder(_api({'core_encoder': 'pe'}), 'pe')
    with pytest.raises(cec.CheckError, match='nothing measured'):
        cec.require_served_encoder(_api({'core_encoder': 'pe'}), 'mobileclip')
    with pytest.raises(cec.CheckError):
        cec.require_served_encoder(_api({}), 'mobileclip')


def test_run_ingests_nothing_when_the_served_encoder_differs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json={'models': {'core_encoder': 'pe'}})

    real = httpx.Client
    monkeypatch.setattr(
        httpx, 'Client', lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )
    code = cec.main(['run', '--dataset', str(tmp_path), '--encoder', 'mobileclip'])
    assert code == 1
    assert paths == ['/']
    assert 'nothing measured' in capsys.readouterr().out


def test_ingest_ids_are_the_sent_names_without_the_failed_ones(tmp_path: Path) -> None:
    (tmp_path / 'a.jpg').write_bytes(b'x')
    (tmp_path / 'b.jpg').write_bytes(b'y')
    client = httpx.Client(
        base_url='http://fake',
        transport=httpx.MockTransport(
            lambda _r: _batch_answer(1, [{'image_id': 'b.jpg', 'error': 'bad'}])
        ),
    )
    ids: list[str] = []
    assert cec.ingest(client, tmp_path, ['a.jpg', 'b.jpg'], ids) == 1
    assert ids == ['a.jpg']


def test_run_checks_name_width_and_encoder_value() -> None:
    api = _api({'core_encoder': 'mobileclip'})
    assert cec.check_run(api, _result(), 'mobileclip') == []
    wrong = cec.check_run(api, _result(image_width=1024), 'mobileclip')
    assert wrong == ['/embed/image width 1024, expected 512']
    assert len(cec.check_run(api, _result(text_encoder=None), 'mobileclip')) == 1
    assert 'core_encoder' in cec.check_run(_api({}), _result(), 'mobileclip')[0]


def test_diff_report_prints_the_signed_difference() -> None:
    text = cec.diff_report({'precision_at_10': 0.62}, {'precision_at_10': 0.7})
    assert text == 'precision at 10: 0.6200 (baseline 0.7000, difference -0.0800)'


class FakeDocker:
    """The docker side of a switch: ``db-migrate`` refuses once (or never), the other steps pass.

    ``timeout_on`` is a word of the argv whose command times out; ``encoders`` is what ``exec ...
    printenv`` answers per service (a missing service has no running container)."""

    def __init__(
        self,
        *,
        refuses: bool = True,
        migrate_fails: bool = False,
        timeout_on: str | None = None,
        encoders: Mapping[str, str] | None = None,
    ) -> None:
        self.refuses = refuses
        self.migrate_fails = migrate_fails
        self.timeout_on = timeout_on
        self.encoders = encoders or {}
        self.migrations = 0
        self.calls: list[tuple[list[str], dict[str, str], float]] = []

    def __call__(
        self, args: Sequence[str], env: Mapping[str, str], timeout_s: float
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(args), dict(env), timeout_s))
        if self.timeout_on is not None and self.timeout_on in args:
            raise cec.StepTimeoutError(
                f'`{" ".join(args)}` did not finish within {timeout_s:.0f} s'
            )
        if 'db-migrate' in args:
            self.migrations += 1
            if self.migrations == 1 and self.refuses:
                out = 'core_library: the frame space holds vectors of another encoder than'
                return subprocess.CompletedProcess(args, 1, '', out)
            if self.migrate_fails:
                return subprocess.CompletedProcess(args, 1, '', 'boom')
            return subprocess.CompletedProcess(args, 0, '', '')
        if 'ps' in args:
            return subprocess.CompletedProcess(args, 0, 'running (Up 3 minutes)\n', '')
        if 'exec' in args:
            service = args[args.index('printenv') - 1]
            if service not in self.encoders:
                return subprocess.CompletedProcess(args, 1, '', 'not running')
            return subprocess.CompletedProcess(args, 0, self.encoders[service] + '\n', '')
        return subprocess.CompletedProcess(args, 0, '', '')


def _batch_answer(
    processed: int, errors: list[dict[str, str]] | None = None, duplicates: int = 0
) -> httpx.Response:
    """The ``POST /ingest/batch`` answer as ``batch_answer`` in ``engine/crates/op_ingest/src/upload/core.rs``
    builds it: counts, with ids only in the failure list (there is no ``results`` list)."""
    return httpx.Response(
        201,
        json={
            'status': 'partial' if errors else 'success',
            'total': processed + duplicates + len(errors or []),
            'processed': processed,
            'duplicates': duplicates,
            'errors_count': len(errors or []),
            'indexed': {'global': processed, 'vehicles': 0, 'people': 0, 'faces': 0, 'ocr': 0},
            'near_duplicates': 0,
            'deferred_ops': 0,
            'duplicate_details': None,
            'error_details': errors or None,
            'near_duplicate_candidates': None,
            'total_time_ms': 1.0,
            'faces_enabled': True,
        },
    )


def _switch_client(
    tmp_path: Path, named: str, deleted: list[str] | None = None
) -> tuple[httpx.Client, Path]:
    deleted = [] if deleted is None else deleted
    (tmp_path / 'images').mkdir()
    gt = _coco(tmp_path)
    for image in json.loads(gt.read_text())['images']:
        (tmp_path / image['file_name']).write_bytes(b'jpeg')

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == '/ingest/batch':
            return _batch_answer(request.read().decode('latin-1').count('name="images"'))
        if request.method == 'DELETE':
            deleted.append(request.url.path)
            return httpx.Response(200, json={})
        return httpx.Response(200, json={'models': {'core_encoder': named}})

    return httpx.Client(base_url='http://fake', transport=httpx.MockTransport(handler)), tmp_path


def test_switch_is_refused_then_erases_the_photos_and_restarts_in_order(tmp_path: Path) -> None:
    deleted: list[str] = []
    client, dataset = _switch_client(tmp_path, 'mobileclip', deleted)
    docker = FakeDocker()
    failed = cec.switch(
        client,
        dataset,
        to='mobileclip',
        compose=['docker', 'compose', '-p', 't'],
        run=docker,
        wait_ready=lambda _c: None,
    )
    assert failed == []
    steps = [' '.join(a[4:]) for a, _, _ in docker.calls]
    assert steps == [
        'run --rm --no-deps -T db-migrate',
        'run --rm --no-deps -T db-migrate',
        (
            'up --no-deps --force-recreate --wait --wait-timeout 600 frame-engine api-py jobs-worker '
            'periodic-worker library-worker library-scan-worker media-analyse-worker phone-ingest-worker'
        ),
    ]
    assert [env['OP_CORE_ENCODER'] for _, env, _ in docker.calls] == ['mobileclip'] * 3
    assert len(deleted) == 20  # one DELETE per switch photo, by the id it was sent with
    assert deleted[0] == '/query/image/both0.jpg'


def test_the_step_timeout_is_compose_own_wait_and_the_scripts_limit_is_a_minute_longer(
    tmp_path: Path,
) -> None:
    client, dataset = _switch_client(tmp_path, 'mobileclip')
    docker = FakeDocker()
    cec.switch(
        client,
        dataset,
        to='mobileclip',
        compose=['docker', 'compose', '-p', 't'],
        step_timeout_s=123,
        run=docker,
        wait_ready=lambda _c: None,
    )
    migrate_a, migrate_b, recreate = docker.calls
    assert migrate_a[2] == migrate_b[2] == 123
    flag = recreate[0].index('--wait-timeout')
    assert recreate[0][flag : flag + 2] == ['--wait-timeout', '123']
    assert recreate[2] == 123 + cec.GRACE_S


def test_switch_reports_a_missing_refusal_and_a_wrong_encoder(tmp_path: Path) -> None:
    client, dataset = _switch_client(tmp_path, 'pe')
    failed = cec.switch(
        client,
        dataset,
        to='mobileclip',
        compose=['docker', 'compose'],
        run=FakeDocker(refuses=False),
        wait_ready=lambda _c: None,
    )
    assert failed == [
        'db-migrate did not refuse to align core with photos of the other encoder',
        "GET / names core_encoder 'pe' after the switch, expected 'mobileclip'",
    ]


def test_a_recreate_that_times_out_is_a_failure_with_the_state_of_every_service(
    tmp_path: Path,
) -> None:
    client, dataset = _switch_client(tmp_path, 'pe')
    docker = FakeDocker(
        timeout_on='--force-recreate',
        encoders={
            'frame-engine': 'mobileclip',
            'api-py': 'pe',
            'jobs-worker': 'mobileclip',
            'periodic-worker': '',
            'library-worker': 'pe',
            'library-scan-worker': 'pe',
            'media-analyse-worker': 'pe',
            'phone-ingest-worker': 'pe',
        },
    )
    lines: list[str] = []
    failed = cec.switch(
        client,
        dataset,
        to='mobileclip',
        compose=['docker', 'compose', '-p', 't'],
        run=docker,
        wait_ready=lambda _c: None,
        report=lines.append,
    )
    assert len(failed) == 1
    assert '--wait-timeout 600' in failed[0]
    assert 'did not finish within 660 s' in failed[0]
    assert lines == [
        'frame-engine: running (Up 3 minutes), OP_CORE_ENCODER=mobileclip',
        'api-py: running (Up 3 minutes), OP_CORE_ENCODER=pe',
        'jobs-worker: running (Up 3 minutes), OP_CORE_ENCODER=mobileclip',
        'periodic-worker: running (Up 3 minutes), OP_CORE_ENCODER=unset (pe)',
        'library-worker: running (Up 3 minutes), OP_CORE_ENCODER=pe',
        'library-scan-worker: running (Up 3 minutes), OP_CORE_ENCODER=pe',
        'media-analyse-worker: running (Up 3 minutes), OP_CORE_ENCODER=pe',
        'phone-ingest-worker: running (Up 3 minutes), OP_CORE_ENCODER=pe',
    ]
    ps = [a for a, _, _ in docker.calls if 'ps' in a]
    assert [a[-1] for a in ps] == list(cec.ENCODER_SERVICES)


def test_a_stack_whose_container_is_gone_is_named_unknown(tmp_path: Path) -> None:
    client, dataset = _switch_client(tmp_path, 'pe')
    lines: list[str] = []
    failed = cec.switch(
        client,
        dataset,
        to='mobileclip',
        compose=['docker', 'compose'],
        run=FakeDocker(migrate_fails=True, encoders={'api-py': 'pe'}),
        wait_ready=lambda _c: None,
        report=lines.append,
    )
    assert failed == ['db-migrate did not align core with mobileclip: boom']
    assert 'api-py: running (Up 3 minutes), OP_CORE_ENCODER=pe' in lines
    unknown = [line for line in lines if line.startswith('jobs-worker: ')]
    assert unknown == [
        'jobs-worker: running (Up 3 minutes), OP_CORE_ENCODER=unknown (no running container answered)'
    ]


def test_a_docker_step_that_runs_too_long_raises_a_clear_error_not_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def slow(argv: list[str], **kw: Any) -> None:
        seen.update(kw)
        raise subprocess.TimeoutExpired(argv, kw['timeout'])

    monkeypatch.setattr(cec.subprocess, 'run', slow)
    with pytest.raises(
        cec.StepTimeoutError, match=r'`docker compose up -d x` did not finish within 7 s'
    ):
        cec._docker(['docker', 'compose', 'up', '-d', 'x'], {'A': 'b'}, 7)
    assert seen['timeout'] == 7
    assert seen['env']['A'] == 'b'


def test_the_services_that_read_the_encoder_are_the_ones_the_switch_recreates() -> None:
    """A service added to the compose file with ``OP_CORE_ENCODER`` must join the switch."""
    from pathlib import Path as FilePath

    import yaml

    root = FilePath(__file__).resolve().parents[2]
    compose = yaml.safe_load((root / 'docker-compose.yml').read_text())
    readers = {
        name
        for name, service in compose['services'].items()
        if any(
            str(item).startswith('OP_CORE_ENCODER=') for item in (service.get('environment') or [])
        )
    }
    assert readers == {cec.MIGRATE_SERVICE, *cec.ENCODER_SERVICES}


def test_ingest_sends_the_paths_as_one_json_array(tmp_path: Path) -> None:
    """``/ingest/batch`` reads ``image_paths`` as one JSON-array form field (the front's core dialect, ``engine/crates/op_ingest/src/upload/core.rs``)."""
    (tmp_path / 'a.jpg').write_bytes(b'x')
    (tmp_path / 'b.jpg').write_bytes(b'y')
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.read())
        return _batch_answer(2)

    client = httpx.Client(base_url='http://fake', transport=httpx.MockTransport(handler))
    assert cec.ingest(client, tmp_path, ['a.jpg', 'b.jpg']) == 2
    body = seen[0].decode('latin-1')
    assert 'name="image_ids"\r\n\r\n["a.jpg", "b.jpg"]\r\n' in body
    assert 'name="image_paths"\r\n\r\n["a.jpg", "b.jpg"]\r\n' in body
    assert body.count('name="image_paths"') == 1
