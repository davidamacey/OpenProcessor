"""Public test files, the two upload protocols and the ``upload`` and ``trigger_cost`` rows (lane EK16)."""

from __future__ import annotations

import io
import random
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from PIL import Image

from scripts.bench import (
    _eval_sets_ch9 as sets,
    _phone_api as api,
    _phone_kit as kit_mod,
    _phone_live as live,
    _phone_rows_upload as rows,
    _phone_upload as up,
    phone_eval,
)
from tests._fake_args import fake_as
from tests.scripts._phone_fakes_upload import FakeBackup, FakeTusClient, FakeTusd, FakeTusError


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from scripts.bench._eval_api import Bar


def relaxed(row: str) -> dict[str, Bar]:
    return {b.name: replace(b, min_photos=1) for b in phone_eval.ROW_BARS[row]}


def jpeg(path: Path, size: tuple[int, int] = (320, 240), shade: int = 90) -> Path:
    Image.new('RGB', size, (shade, 120, 200)).save(path, 'JPEG')
    return path


# ------------------------------------------------------------------ the public files


def test_the_size_plan_spans_the_range_in_order_and_follows_the_seed() -> None:
    plan = live.size_plan(200, random.Random(0))
    assert len(plan) == 200
    assert plan[0] == 10_000
    assert plan[-1] == 400 * 1024 * 1024
    assert plan == sorted(plan)
    assert plan == live.size_plan(200, random.Random(0))
    assert plan != live.size_plan(200, random.Random(1))


def test_cut_offsets_are_distinct_ascending_and_inside_the_file() -> None:
    cuts = live.cut_offsets(1_000_000, 10, random.Random(3))
    assert len(cuts) == 10
    assert cuts == sorted(set(cuts))
    assert cuts[0] > 0
    assert cuts[-1] < 1_000_000
    assert live.cut_offsets(3, 10, random.Random(3)) == [1, 2]
    assert live.cut_offsets(1, 10, random.Random(3)) == []


@pytest.mark.parametrize('extra', [0, 1, 3, 4, 65_537, 65_540, 65_541, 300_000])
def test_a_padded_jpeg_is_exactly_the_size_asked_and_still_an_image(
    tmp_path: Path, extra: int
) -> None:
    base = live.encode_base(jpeg(tmp_path / 'a.jpg'), 10**9)
    padded = live.pad_jpeg(base, len(base) + extra, filler_seed=1)
    assert len(padded) == len(base) + extra
    with Image.open(io.BytesIO(padded)) as image:
        image.load()
        assert image.size == (320, 240)


def test_padding_with_different_seeds_gives_different_bytes_and_cannot_shrink(
    tmp_path: Path,
) -> None:
    base = live.encode_base(jpeg(tmp_path / 'a.jpg'), 10**9)
    assert live.pad_jpeg(base, len(base) + 5_000, 1) != live.pad_jpeg(base, len(base) + 5_000, 2)
    with pytest.raises(ValueError, match='cannot be padded down'):
        live.pad_jpeg(base, len(base) - 1, 1)


def test_the_upload_plan_makes_one_file_per_size_with_a_manifest(tmp_path: Path) -> None:
    pool = [jpeg(tmp_path / f'p{i}.jpg', shade=60 + i) for i in range(3)]
    tree = sets.WorkTree(tmp_path / 'work')
    sizes = [10_000, 70_000, 200_000, 200_001]
    manifest = live.make_upload_plan(tree, pool, sizes, seed=0)
    files = sorted((tmp_path / 'work' / 'upload' / 'files').glob('*.jpg'))
    assert [f.stat().st_size for f in files] == sizes
    assert len({f.read_bytes() for f in files}) == 4
    assert {f['path'] for f in manifest['files']} >= {f'files/{x.name}' for x in files}
    assert manifest['sources'][0]['licence']


class Recorder:
    def __init__(self) -> None:
        self.tags: list[tuple[str, dict[str, Any]]] = []

    def set_tags(self, path: Path, tags: Mapping[str, str | int | float]) -> None:
        self.tags.append((path.name, dict(tags)))

    def get_tag(self, path: Path, tag: str) -> str | None:
        return None

    def write_xmp(self, path: Path, packet: bytes) -> None:
        raise AssertionError('not used')


def test_live_and_edited_photos_make_pairs_with_one_content_identifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = [jpeg(tmp_path / f'p{i:02d}.jpg', shade=40 + i) for i in range(40)]

    def fake_clip(clip: Path, dest: Path, start: float) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b'mov')

    monkeypatch.setattr(live, 'cut_clip', fake_clip)
    exif = Recorder()
    manifest = live.make_live_and_edited(
        sets.WorkTree(tmp_path / 'w'), pool, tmp_path / 'clip.mp4', exif, seed=0
    )
    truth = manifest['truth']
    assert len(truth['live']) == live.LIVE_PHOTOS
    assert len(truth['edited']) == live.EDITED_PHOTOS
    ids = [t['content_id'] for t in truth['live']]
    assert len(set(ids)) == len(ids)
    assert [tags['Keys:ContentIdentifier'] for _, tags in exif.tags] == ids
    for pair in truth['edited']:
        assert pair['recipe'].endswith('.AAE')
        base = tmp_path / 'w' / 'live'
        assert (base / pair['edited']).read_bytes() != (base / pair['original']).read_bytes()


# ------------------------------------------------------------------ the IETF draft requests


def test_interop_three_says_incomplete_and_four_to_six_say_complete() -> None:
    assert up.complete_header(3, True) == {'Upload-Incomplete': '?0'}
    assert up.complete_header(3, False) == {'Upload-Incomplete': '?1'}
    for version in (4, 5, 6):
        assert up.complete_header(version, True) == {'Upload-Complete': '?1'}
        assert up.complete_header(version, False) == {'Upload-Complete': '?0'}


@pytest.mark.parametrize('version', [3, 4, 5, 6])
def test_a_draft_upload_cut_and_resumed_stores_the_file_byte_for_byte(
    tmp_path: Path, version: int
) -> None:
    path = tmp_path / 'f.bin'
    path.write_bytes(random.Random(5).randbytes(900_000))
    server = FakeTusd()
    with httpx.Client(transport=server, base_url='http://t') as client:
        out = up.ietf_upload(
            client,
            'http://t/phone/v1/uploads/',
            path,
            version,
            {'OP-Role': 'original'},
            [100, 400_000, 700_001],
        )
    assert out.ok
    assert out.url == 'http://t/phone/v1/uploads/abc'
    assert bytes(server.data) == path.read_bytes()
    assert out.cuts >= 3
    assert (out.image_id, out.result) == ('id1', 'accepted')
    sent = [h for m, h in server.requests if m in ('POST', 'PATCH')]
    assert all(h['upload-draft-interop-version'] == str(version) for h in sent)
    assert all(h['op-role'] == 'original' for h in sent)
    flag = 'upload-incomplete' if version == 3 else 'upload-complete'
    assert all(flag in h for h in sent)
    assert all(h['content-type'] == up.PARTIAL for m, h in server.requests if m == 'PATCH')


def test_a_draft_upload_with_no_cut_is_one_complete_creation(tmp_path: Path) -> None:
    path = tmp_path / 'f.bin'
    path.write_bytes(b'x' * 5_000)
    server = FakeTusd()
    with httpx.Client(transport=server) as client:
        out = up.ietf_upload(client, 'http://t/phone/v1/uploads/', path, 6, {}, [])
    assert [m for m, _ in server.requests] == ['POST']
    assert out.ok
    assert out.result == 'accepted'


def test_a_refused_creation_is_returned_with_its_status_and_body(tmp_path: Path) -> None:
    path = tmp_path / 'f.bin'
    path.write_bytes(b'x' * 100)
    server = FakeTusd(refuse_creation=413)
    with httpx.Client(transport=server) as client:
        out = up.ietf_upload(client, 'http://t/u/', path, 6, {}, [10])
    assert not out.ok
    assert out.status == 413
    assert 'quota_exceeded' in out.body


def test_the_tusd_log_names_a_creation_by_its_url() -> None:
    log = 'time=1 level=INFO msg=UploadCreated id=abc size=9 url=http://t/phone/v1/uploads/abc\nother line'
    assert up.creation_logged(log, 'http://t/phone/v1/uploads/abc')
    assert not up.creation_logged(log, 'http://t/phone/v1/uploads/zzz')
    assert not up.creation_logged(
        'url=http://t/phone/v1/uploads/abc only', 'http://t/phone/v1/uploads/abc'
    )


# ------------------------------------------------------------------ tus 1.0 through tuspy


def test_a_tus_upload_stops_at_each_cut_and_resumes_on_the_same_url(tmp_path: Path) -> None:
    path = jpeg(tmp_path / 'f.jpg')
    made: list[FakeTusClient] = []

    def factory(url: str, headers: Any) -> FakeTusClient:
        made.append(FakeTusClient(url, headers))
        return made[0]

    headers = {'Authorization': 'Bearer secret', 'OP-Library': 'p', 'OP-Role': 'original'}
    out = up.tus_upload(
        'http://t/u/', path, headers, [100, 200], client_factory=factory, error=FakeTusError
    )
    client = made[0]
    assert [c for c in client.calls if c[0] == 'upload'] == [
        ('upload', 100, None),
        ('upload', 200, 'http://t/phone/v1/uploads/xyz'),
        ('upload', None, 'http://t/phone/v1/uploads/xyz'),
    ]
    assert out.ok
    assert out.cuts == 2
    assert (out.image_id, out.result) == ('id1', 'accepted')
    assert client.headers['Authorization'] == 'Bearer secret'  # a header on every request
    assert all('Authorization' not in m for m in client.metadata)  # never in the stored upload info


def test_a_tus_refusal_is_an_outcome_with_the_status_and_the_served_body(tmp_path: Path) -> None:
    client = FakeTusClient('u', {})
    client.fail_with = FakeTusError(400, '{"error": "digest_mismatch"}')
    out = up.tus_upload(
        'u',
        jpeg(tmp_path / 'f.jpg'),
        {},
        [],
        client_factory=lambda u, h: client,
        error=FakeTusError,
    )
    assert not out.ok
    assert out.status == 400
    assert 'digest_mismatch' in out.body


# ------------------------------------------------------------------ the upload row


def fixed_plan(tmp_path: Path, n: int) -> list[Path]:
    (tmp_path / 'plan').mkdir()
    return [jpeg(tmp_path / 'plan' / f'f{i}.jpg', shade=30 + 20 * i) for i in range(n)]


def public_data_root(tmp_path: Path) -> Path:
    data_root = tmp_path / 'data'
    (data_root / 'op-bench-v1' / 'manifests').mkdir(parents=True)
    (data_root / 'op-bench-v1' / 'manifests' / 'coco2k.txt').write_text('')
    (data_root / 'coco_val2017' / 'val2017').mkdir(parents=True)
    jpeg(data_root / 'coco_val2017' / 'val2017' / '000001.jpg')
    return data_root


def make_upload_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options: Any
) -> tuple[kit_mod.Kit, FakeBackup, list[Path]]:
    server = FakeBackup()
    paths = fixed_plan(tmp_path, 4)
    data_root = public_data_root(tmp_path)
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(server.handler))
    opts = {
        'upload_url': 'http://t/phone/v1/uploads/',
        'limit_bytes': 1_000_000,
        'key': 'k',
        'data_root': data_root,
        'interop': [6],
        **options,
    }
    kit = kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path / 'work'), 0, opts, timeout=5)
    monkeypatch.setattr(rows, 'plan_files', lambda k, n: paths)

    def fake_run(
        k: kit_mod.Kit, path: Path, protocol: str, headers: Any, base: str, client: Any
    ) -> up.Outcome:
        facts = rows.file_facts(path)
        server.stored[facts['image_id']] = facts['sha256']
        return up.Outcome(
            status=204, result='accepted', protocol=protocol, cuts=3, answer_seconds=0.1
        )

    monkeypatch.setattr(rows, 'run_one', fake_run)
    monkeypatch.setattr(
        rows,
        'tus_upload',
        lambda *a, **k: up.Outcome(status=400, body='digest_mismatch', protocol='tus'),
    )
    return kit, server, paths


def refusing_transport(server: FakeBackup) -> httpx.MockTransport:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith('/phone/v1/uploads'):
            return httpx.Response(413 if 'authorization' in request.headers else 401)
        return server.handler(request)

    return httpx.MockTransport(answer)


def test_the_upload_row_passes_when_every_file_is_kept_once_and_nothing_is_sent_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, paths = make_upload_world(tmp_path, monkeypatch, tusd_log=None)
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    got = {v['bar']: v['verdict'] for v in out}
    assert got.pop('upload_draft_creations_logged') == 'not_measured'
    assert set(got.values()) == {'pass'}, got
    assert next(v for v in out if v['bar'] == 'upload_files_failed')['n'] == len(paths)


def test_a_file_the_server_did_not_keep_or_stored_twice_or_would_take_again_fails_its_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, _ = make_upload_world(tmp_path, monkeypatch)
    real = rows.run_one
    seen: list[str] = []

    def lossy(k: kit_mod.Kit, path: Path, *a: Any) -> up.Outcome:
        seen.append(path.name)
        outcome = real(k, path, *a)
        if (
            len(seen) == 1
        ):  # stored with different bytes: the digest the phone sent is not what is held
            server.stored[rows.file_facts(path)['image_id']] = 'f' * 64
        if len(seen) == 2:  # a duplicate row the server holds besides the photo
            server.stored['extra-copy'] = 'e' * 64
        return outcome

    monkeypatch.setattr(rows, 'run_one', lossy)
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    got = {v['bar']: v['verdict'] for v in out}
    assert got['upload_sha256_not_kept'] == 'fail'
    assert got['upload_duplicates_stored'] == 'fail'


def test_a_plan_whose_file_the_server_never_stored_would_send_it_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, _ = make_upload_world(tmp_path, monkeypatch)
    real = rows.run_one
    count: list[int] = []

    def forgetful(k: kit_mod.Kit, path: Path, *a: Any) -> up.Outcome:
        count.append(1)
        outcome = real(k, path, *a)
        if len(count) == 1:  # the answer said accepted, nothing was kept
            server.stored.pop(rows.file_facts(path)['image_id'])
        return outcome

    monkeypatch.setattr(rows, 'run_one', forgetful)
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    got = {v['bar']: v['verdict'] for v in out}
    assert got['upload_second_run_files_sent'] == 'fail'
    assert got['upload_sha256_not_kept'] == 'fail'


def test_a_refused_upload_that_is_not_ingested_counts_as_a_failed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, _ = make_upload_world(tmp_path, monkeypatch)
    monkeypatch.setattr(rows, 'run_one', lambda *a: up.Outcome(status=500, protocol='tus'))
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    assert next(v for v in out if v['bar'] == 'upload_files_failed')['verdict'] == 'fail'


def test_the_refusals_need_a_limit_and_a_credential_to_be_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, _ = make_upload_world(tmp_path, monkeypatch, limit_bytes=None, key=None)
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    got = {v['bar']: v['verdict'] for v in out}
    assert got['upload_over_limit_accepted'] == 'not_measured'
    assert got['upload_no_credential_accepted'] == 'not_measured'


def test_a_server_that_takes_a_request_with_no_credential_fails_the_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, _ = make_upload_world(tmp_path, monkeypatch)
    out = rows.row_upload(
        kit,
        relaxed('upload'),
        transport=httpx.MockTransport(
            lambda r: (
                httpx.Response(201) if r.url.path.startswith('/phone/v1') else server.handler(r)
            )
        ),
    )
    got = {v['bar']: v['verdict'] for v in out}
    assert got['upload_no_credential_accepted'] == 'fail'
    assert got['upload_over_limit_accepted'] == 'fail'


def test_the_upload_row_reads_the_address_and_the_limit_the_config_model_names(
    tmp_path: Path,
) -> None:
    served = {'upload_base_url': 'http://t/phone/v1/uploads/', 'upload_max_bytes': 52_428_800}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith('/phone/config')
        return httpx.Response(200, json=served)

    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(handler))
    kit = kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, {}, timeout=5)
    assert rows.upload_base(kit) == 'http://t/phone/v1/uploads/'
    assert rows.served_limit(kit) == 52_428_800


def small_sizes(files: int, _seed: int) -> list[int]:
    return [10_000 + 1_000 * i for i in range(files)]


def test_the_plan_has_as_many_files_as_asked_each_time_the_count_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rows, 'plan_sizes', small_sizes)
    opts = {'data_root': public_data_root(tmp_path)}
    kit = kit_mod.Kit(
        fake_as(api.PhoneHttp, None), 'p', sets.WorkTree(tmp_path / 'work'), 0, opts, timeout=5
    )
    for files in (5, 3, 6):
        paths = rows.plan_files(kit, files)
        assert [p.stat().st_size for p in paths] == small_sizes(files, 0)
        on_disk = sorted((tmp_path / 'work' / 'upload' / 'files').glob('*.jpg'))
        assert on_disk == paths  # a smaller plan leaves no file of a larger one


def test_a_plan_of_the_same_sizes_is_reused_not_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rows, 'plan_sizes', small_sizes)
    opts = {'data_root': public_data_root(tmp_path)}
    kit = kit_mod.Kit(
        fake_as(api.PhoneHttp, None), 'p', sets.WorkTree(tmp_path / 'work'), 0, opts, timeout=5
    )
    first = [p.read_bytes() for p in rows.plan_files(kit, 4)]
    monkeypatch.setattr(live, 'make_upload_plan', lambda *a: pytest.fail('made again'))
    assert [p.read_bytes() for p in rows.plan_files(kit, 4)] == first


def test_the_prepared_plan_and_the_row_draw_the_same_sizes() -> None:
    assert rows.plan_sizes(200, 7) == live.size_plan(200, random.Random(7))


def test_a_plan_with_files_over_the_served_limit_waits_and_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, paths = make_upload_world(tmp_path, monkeypatch, limit_bytes=1_000)
    monkeypatch.setattr(rows, 'run_one', lambda *a: pytest.fail('a file was sent'))
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    assert [(v['bar'], v['verdict']) for v in out] == [('upload_files_failed', 'not_measured')]
    assert (
        f'{len(paths)} of {len(paths)} plan files are over the served upload_max_bytes 1000'
        in out[0]['reason']
    )
    assert 'OP_PHONE_UPLOAD_MAX_BYTES' in out[0]['reason']


def test_the_upload_row_waits_for_its_inputs(tmp_path: Path) -> None:
    server = FakeBackup()
    http = api.PhoneHttp('http://t', 'p', transport=httpx.MockTransport(server.handler))
    kit = kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, {}, timeout=5)
    out = rows.row_upload(kit, relaxed('upload'))
    assert out[0]['verdict'] == 'not_measured'
    assert 'upload_base_url' in out[0]['reason']


def test_the_wrong_digest_row_fails_when_the_upload_is_accepted_or_the_photo_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, _, _ = make_upload_world(tmp_path, monkeypatch)
    ok = rows.wrong_digest(kit, relaxed('upload'), 'http://t/u/', 'dev', 'k')
    assert ok['verdict'] == 'pass'
    monkeypatch.setattr(rows, 'tus_upload', lambda *a, **k: up.Outcome(status=204, protocol='tus'))
    assert rows.wrong_digest(kit, relaxed('upload'), 'http://t/u/', 'dev', 'k')['verdict'] == 'fail'


def test_the_draft_creation_check_reads_the_saved_tusd_log(tmp_path: Path) -> None:
    log = tmp_path / 'tusd.log'
    log.write_text('msg=UploadCreated url=http://t/u/1\nmsg=UploadCreated url=http://t/u/2\n')
    outcomes = [up.Outcome(status=204, url=f'http://t/u/{i}', protocol='ietf-6') for i in (1, 2, 3)]
    http = api.PhoneHttp(
        'http://t', 'p', transport=httpx.MockTransport(lambda r: httpx.Response(200))
    )
    kit = kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, {'tusd_log': log}, timeout=5)
    verdict = rows.creation_log_row(kit, relaxed('upload'), outcomes)
    assert (verdict['k'], verdict['n']) == (1, 3)
    assert verdict['verdict'] == 'fail'


def test_the_answer_items_of_the_phone_routes_are_read_by_one_function() -> None:
    assert rows.item_state({'ref': 'a', 'status': 'kept'}) == 'kept'
    assert rows.item_state({'ref': 'a', 'state': 'absent'}) == 'absent'
    with pytest.raises(KeyError):
        rows.item_state({'ref': 'a'})
    assert [len(b) for b in rows.batched([{'ref': str(i)} for i in range(1_200)], 500)] == [
        500,
        500,
        200,
    ]


# ------------------------------------------------------------------ trigger cost


def cost_kit(tmp_path: Path, **options: Any) -> kit_mod.Kit:
    http = api.PhoneHttp(
        'http://t', 'p', transport=httpx.MockTransport(lambda r: httpx.Response(200))
    )
    base = {
        'scratch_project': ['a', 'b'], 'psql_cmd': 'psql', 'trigger_fn_like': 'op_phone_mark%',
        'ingest_folder': '/data/f', 'api': 'http://t', 'photos': 5_000, **options,
    }  # fmt: skip
    return kit_mod.Kit(http, 'p', sets.WorkTree(tmp_path), 0, base, timeout=5)


def patch_cost(
    monkeypatch: pytest.MonkeyPatch, seconds: dict[str, float], fail_second: bool = False
) -> list[str]:
    log: list[str] = []

    def fake_psql(command: str, sql: str) -> list[list[str]]:
        log.append(sql.split(' TRIGGER', maxsplit=1)[0] if 'ALTER' in sql else sql[:6])
        if 'pg_trigger' in sql:
            return [['public.photo_state', 't1'], ['public.photos', 't2']]
        if 'pg_total_relation_size' in sql:
            return [['1000', '10']] if log.count('SELECT') < 3 else [['9000', '510']]
        return []

    def fake_loader(project: str, folder: str, api_url: str) -> dict[str, Any]:
        if fail_second and project == 'b':
            raise kit_mod.SetupError('boom')
        return {'elapsed_s': seconds[project]}

    monkeypatch.setattr(rows, 'psql', fake_psql)
    monkeypatch.setattr(rows, 'run_loader', fake_loader)
    return log


def test_the_trigger_cost_is_the_extra_time_over_the_run_without_triggers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = patch_cost(monkeypatch, {'a': 102.0, 'b': 100.0})
    out = rows.row_trigger_cost(cost_kit(tmp_path), relaxed('trigger_cost'))
    cost = out[0]
    assert cost['verdict'] == 'pass'
    assert cost['value'] == pytest.approx(0.02)
    assert out[1]['measured']['bytes_per_100k_marks'] == pytest.approx(8000 / 500 * 100_000)
    assert [x for x in log if x.startswith('ALTER')] == [
        'ALTER TABLE public.photo_state DISABLE', 'ALTER TABLE public.photos DISABLE',
        'ALTER TABLE public.photo_state ENABLE', 'ALTER TABLE public.photos ENABLE',
    ]  # fmt: skip


def test_more_than_five_percent_extra_time_fails_the_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_cost(monkeypatch, {'a': 106.0, 'b': 100.0})
    assert (
        rows.row_trigger_cost(cost_kit(tmp_path), relaxed('trigger_cost'))[0]['verdict'] == 'fail'
    )


def test_the_triggers_are_switched_back_on_when_the_second_ingest_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = patch_cost(monkeypatch, {'a': 100.0, 'b': 100.0}, fail_second=True)
    with pytest.raises(kit_mod.SetupError):
        rows.row_trigger_cost(cost_kit(tmp_path), relaxed('trigger_cost'))
    assert log[-2:] == ['ALTER TABLE public.photo_state ENABLE', 'ALTER TABLE public.photos ENABLE']


def test_the_trigger_cost_waits_for_its_flags_and_refuses_an_unsafe_function_pattern(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = rows.row_trigger_cost(cost_kit(tmp_path, scratch_project=['a']), relaxed('trigger_cost'))
    assert out[0]['verdict'] == 'not_measured'
    with pytest.raises(kit_mod.SetupError, match='may hold only'):
        rows.mark_triggers('psql', "x'; DROP TABLE photos; --")
    patch_cost(monkeypatch, {'a': 1.0, 'b': 1.0})
    assert (
        rows.row_trigger_cost(
            cost_kit(tmp_path, trigger_fn_like='op_phone%'), relaxed('trigger_cost')
        )[0]['bar']
        == 'trigger_cost_overhead_fraction'
    )


def too_large_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: up.Outcome
) -> tuple[kit_mod.Kit, FakeBackup, list[Path]]:
    """Four plan files; the two largest are refused by the fake service with ``refusal``, the rest are kept."""
    kit, server, paths = make_upload_world(tmp_path, monkeypatch)
    for i, path in enumerate(paths[2:], start=1):
        path.write_bytes(path.read_bytes() + b'\0' * (50_000 * i))
    kept = rows.run_one

    def run(k: kit_mod.Kit, path: Path, protocol: str, *a: Any) -> up.Outcome:
        if path in paths[2:]:
            return refusal
        return kept(k, path, protocol, *a)

    monkeypatch.setattr(rows, 'run_one', run)
    return kit, server, paths


PHOTO_TOO_LARGE = up.Outcome(
    status=413, body='{"detail": {"error": "photo_too_large"}}', protocol='tus'
)


def test_photos_above_the_engine_limit_are_refused_as_designed_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, _ = too_large_world(tmp_path, monkeypatch, PHOTO_TOO_LARGE)
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    got = {v['bar']: v for v in out}
    failed = got['upload_files_failed']
    assert failed['verdict'] == 'pass', failed
    assert failed['refused_as_designed'] == 2
    assert got['upload_sha256_not_kept']['verdict'] == 'pass'
    assert got['upload_second_run_files_sent']['verdict'] == 'pass'


def test_any_other_refusal_of_a_plan_file_still_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = up.Outcome(status=413, body='{"detail": {"error": "quota_exceeded"}}')
    kit, server, _ = too_large_world(tmp_path, monkeypatch, other)
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    failed = next(v for v in out if v['bar'] == 'upload_files_failed')
    assert failed['verdict'] == 'fail'
    assert failed.get('refused_as_designed', 0) == 0


def test_a_too_large_refusal_of_a_file_below_one_that_was_kept_still_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, paths = make_upload_world(tmp_path, monkeypatch)
    paths[3].write_bytes(paths[3].read_bytes() + b'\0' * 100_000)
    kept = rows.run_one
    monkeypatch.setattr(
        rows,
        'run_one',
        lambda k, path, protocol, *a: (
            PHOTO_TOO_LARGE if path == paths[0] else kept(k, path, protocol, *a)
        ),
    )
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    assert next(v for v in out if v['bar'] == 'upload_files_failed')['verdict'] == 'fail'


def test_only_the_three_answers_of_the_async_server_are_tolerated() -> None:
    assert rows.TOLERATED_RESULTS == ('accepted', 'duplicate', 'member')
    assert 'ingested' not in rows.TOLERATED_RESULTS


# ------------------------------------------------------------------ the wait for `kept` and the answer time


def waits_recorded(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waits: list[float] = []
    monkeypatch.setattr(rows, 'pause', waits.append)
    return waits


def test_verify_is_asked_again_after_recheck_after_s_until_every_file_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, _ = make_upload_world(tmp_path, monkeypatch)
    server.processing_rounds = 2
    server.recheck_after_s = 7
    waits = waits_recorded(monkeypatch)
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    got = {v['bar']: v['verdict'] for v in out}
    assert waits == [7, 7]
    assert got['upload_sha256_not_kept'] == 'pass'
    assert got['upload_processing_left_after_wait'] == 'pass'


def test_a_file_still_processing_at_the_bound_fails_the_wait_bar_and_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, paths = make_upload_world(tmp_path, monkeypatch)
    server.processing_rounds = 10_000
    server.recheck_after_s = 60
    waits = waits_recorded(monkeypatch)
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    got = {v['bar']: v for v in out}
    assert sum(waits) <= rows.VERIFY_WAIT_SECONDS
    assert got['upload_processing_left_after_wait']['verdict'] == 'fail'
    assert got['upload_processing_left_after_wait']['k'] == len(paths)
    assert got['upload_sha256_not_kept']['verdict'] == 'fail'


def test_the_answer_time_is_a_p95_over_files_up_to_20_mb_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, _ = make_upload_world(tmp_path, monkeypatch)
    waits_recorded(monkeypatch)
    seconds = iter([0.2, 0.3, 5.0, 0.4])

    def timed_run(k: kit_mod.Kit, path: Path, protocol: str, *a: Any) -> up.Outcome:
        facts = rows.file_facts(path)
        server.stored[facts['image_id']] = facts['sha256']
        return up.Outcome(
            status=204, result='accepted', protocol=protocol, answer_seconds=next(seconds)
        )

    monkeypatch.setattr(rows, 'run_one', timed_run)
    monkeypatch.setattr(rows, 'ANSWER_MAX_BYTES', 10)  # every test file is larger: none counts
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    assert {v['bar']: v for v in out}['upload_answer_p95_seconds']['verdict'] == 'too_few'


def test_a_slow_final_answer_fails_the_answer_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kit, server, _ = make_upload_world(tmp_path, monkeypatch)
    waits_recorded(monkeypatch)
    seconds = iter([0.2, 0.3, 5.0, 0.4])

    def timed_run(k: kit_mod.Kit, path: Path, protocol: str, *a: Any) -> up.Outcome:
        facts = rows.file_facts(path)
        server.stored[facts['image_id']] = facts['sha256']
        return up.Outcome(
            status=204, result='accepted', protocol=protocol, answer_seconds=next(seconds)
        )

    monkeypatch.setattr(rows, 'run_one', timed_run)
    out = rows.row_upload(kit, relaxed('upload'), transport=refusing_transport(server))
    bar = {v['bar']: v for v in out}['upload_answer_p95_seconds']
    assert bar['verdict'] == 'fail'
    assert bar['value'] > 1.0


def test_the_final_request_of_each_protocol_is_timed(tmp_path: Path) -> None:
    path = jpeg(tmp_path / 'a.jpg')
    done = up.ietf_upload(
        httpx.Client(transport=FakeTusd()), 'http://t/phone/v1/uploads/', path, 6, {}, []
    )
    assert done.answer_seconds is not None
    assert done.answer_seconds >= 0
    tus = up.tus_upload('http://t/', path, {}, [], client_factory=FakeTusClient, error=FakeTusError)
    assert tus.answer_seconds is not None
