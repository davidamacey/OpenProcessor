"""Tests for scripts/release/image_footprint.py on recorded `docker save` streams.

No Docker runs here: a fake `docker` script prints a hand-built `docker save` tar (the classic
manifest.json layout and the OCI blobs/sha256 layout), so the size method is checked end to end.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).resolve().parents[2] / 'scripts' / 'release' / 'image_footprint.py'


def _load():
    spec = importlib.util.spec_from_file_location('image_footprint', MODULE_PATH)
    assert spec
    assert spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules['image_footprint'] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def fp():
    return _load()


def diff_id(name: str) -> str:
    return 'sha256:' + hashlib.sha256(name.encode()).hexdigest()


def make_save(
    layers: list[tuple[str, int]],
    *,
    oci: bool = False,
    history_gaps: bool = True,
    blob_name_differs: bool = False,
) -> bytes:
    """A `docker save` tar of one image: layers is [(layer name, uncompressed size)] bottom first."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tar:

        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        history = []
        for name, _ in layers:
            if history_gaps:
                history.append({'created_by': f'ENV before {name}', 'empty_layer': True})
            history.append({'created_by': f'RUN {name}'})
        config = {
            'rootfs': {'type': 'layers', 'diff_ids': [diff_id(n) for n, _ in layers]},
            'history': history,
        }
        config_name = 'blobs/sha256/' + 'c' * 64 if oci else 'config.json'
        paths = []
        for name, size in layers:
            hexid = diff_id(name).split(':')[1]
            if blob_name_differs:
                hexid = (
                    'f' * 64
                )  # a gzip blob of the containerd store is named by its compressed digest
            paths.append(f'blobs/sha256/{hexid}' if oci else f'{hexid}/layer.tar')
            add(paths[-1], b'\0' * size)
        add(config_name, json.dumps(config).encode())
        add('manifest.json', json.dumps([{'Config': config_name, 'Layers': paths}]).encode())
    return buf.getvalue()


def saved_diff_ids(data: bytes) -> list[str]:
    """The diff ids of a recorded save, as `docker image inspect` lists them."""
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:

        def read(name: str):
            handle = tar.extractfile(name)
            assert handle
            return json.loads(handle.read())

        ids: list[str] = read(read('manifest.json')[0]['Config'])['rootfs']['diff_ids']
        return ids


def saves_run(tmp_path: Path) -> list[str]:
    """The images `docker save` ran for since the last call, sorted (saves run side by side)."""
    calls = tmp_path / 'calls'
    names = sorted(calls.read_text().split()) if calls.exists() else []
    calls.unlink(missing_ok=True)
    return names


def fake_docker(tmp_path: Path, saves: dict[str, bytes]) -> str:
    """A `docker` executable: `save REF` prints the recorded tar of REF (and is noted in `calls`), `image inspect`
    answers its diff ids."""
    store = tmp_path / 'saves'
    store.mkdir()
    for ref, data in saves.items():
        path = store / ref.replace('/', '_').replace(':', '_')
        path.write_bytes(data)
        path.with_name(path.name + '.ids').write_text(json.dumps(saved_diff_ids(data)))
    script = tmp_path / 'docker'
    script.write_text(
        '#!/bin/bash\n'
        f'f="{store}/$(echo "${{@: -1}}" | tr "/:" "__")"\n'
        '[[ -f "$f" ]] || { echo "no such image: ${@: -1}" >&2; exit 1; }\n'
        'case "$1 $2" in\n'
        f'  save*) echo "$2" >> "{tmp_path}/calls"; cat "$f" ;;\n'
        '  "image inspect") cat "$f.ids" ;;\n'
        '  *) exit 9 ;;\n'
        'esac\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def test_layer_sizes_are_exact_and_in_diff_id_order(fp):
    data = make_save([('a', 5000), ('b', 0), ('c', 12345)])
    layers = fp.read_layers(io.BytesIO(data))
    assert layers == [(diff_id('a'), 5000), (diff_id('b'), 0), (diff_id('c'), 12345)]


def test_zero_size_layer_and_empty_history_rows_do_not_shift_sizes(fp):
    # the config history interleaves empty_layer rows; positions in `docker history` would shift
    data = make_save([('a', 100), ('empty', 0), ('c', 300)], history_gaps=True)
    sizes = dict(fp.read_layers(io.BytesIO(data)))
    assert sizes[diff_id('c')] == 300
    assert sizes[diff_id('empty')] == 0


def test_oci_layout_is_read_like_the_classic_layout(fp):
    data = make_save([('a', 700), ('b', 900)], oci=True)
    assert fp.read_layers(io.BytesIO(data)) == [(diff_id('a'), 700), (diff_id('b'), 900)]


def test_a_compressed_oci_blob_is_refused_not_miscounted(fp):
    data = make_save([('a', 700)], oci=True, blob_name_differs=True)
    with pytest.raises(fp.FootprintError, match='compressed'):
        fp.read_layers(io.BytesIO(data))


def test_images_sharing_a_prefix_count_the_shared_layers_once(fp, tmp_path):
    base = [('os', 1000), ('py', 4000)]
    docker = fake_docker(
        tmp_path,
        {
            'ns/api:1': make_save([*base, ('app', 200)]),
            'ns/ml:1': make_save([*base, ('torch', 6000)]),
        },
    )
    report = fp.measure(['ns/api:1', 'ns/ml:1'], docker_bin=docker, timeout=30)
    api, ml = report.images
    assert (api.size, api.new) == (5200, 5200)
    assert (ml.size, ml.new) == (11000, 6000)
    assert report.distinct == 11200


def test_a_layer_repeated_inside_one_image_is_counted_once_in_the_distinct_total(fp, tmp_path):
    docker = fake_docker(tmp_path, {'ns/a:1': make_save([('x', 10), ('y', 20), ('x', 10)])})
    report = fp.measure(['ns/a:1'], docker_bin=docker, timeout=30)
    assert report.images[0].size == 40
    assert report.distinct == 30


def test_a_missing_image_is_an_error_naming_it(fp, tmp_path):
    docker = fake_docker(tmp_path, {})
    with pytest.raises(fp.FootprintError, match=r'ns/gone:1'):
        fp.measure(['ns/gone:1'], docker_bin=docker, timeout=30)


# ── known layers are not saved again ─────────────────────────────────────────────────────────

BASE = [('os', 1000), ('py', 4000)]


def _measured(report) -> list[tuple[str, int, int, list[tuple[str, int]]]]:
    return [(i.ref, i.size, i.new, i.layers) for i in report.images]


def test_a_second_measurement_saves_only_the_image_with_an_unknown_layer(fp, tmp_path):
    cache = tmp_path / 'cache' / 'layers.tsv'
    saves = {'ns/api:1': make_save([*BASE, ('app', 200)]), 'ns/ml:1': make_save([*BASE, ('t', 6)])}
    docker = fake_docker(tmp_path, saves)
    refs = list(saves)
    first = fp.measure(refs, docker_bin=docker, timeout=30, layer_cache=cache)
    assert saves_run(tmp_path) == refs
    again = fp.measure(refs, docker_bin=docker, timeout=30, layer_cache=cache)
    assert saves_run(tmp_path) == []
    assert _measured(again) == _measured(first) == _measured(fp.measure(refs, docker_bin=docker))
    saves_run(tmp_path)
    (tmp_path / 'saves' / 'ns_api_1').unlink()  # the api image changed its top layer
    (tmp_path / 'next').mkdir()
    saves['ns/api:1'] = make_save([*BASE, ('app2', 300)])
    docker = fake_docker(tmp_path / 'next', saves)
    changed = fp.measure(refs, docker_bin=docker, timeout=30, layer_cache=cache)
    assert saves_run(tmp_path / 'next') == ['ns/api:1']
    assert [i.size for i in changed.images] == [5300, 5006]


def test_an_image_whose_layers_are_all_in_a_bigger_one_is_not_saved(fp, tmp_path):
    saves = {'ns/base:1': make_save(BASE), 'ns/ml:1': make_save([*BASE, ('t', 6000)])}
    docker = fake_docker(tmp_path, saves)
    report = fp.measure(list(saves), docker_bin=docker, timeout=30)
    assert saves_run(tmp_path) == ['ns/ml:1']
    assert [(i.size, i.new) for i in report.images] == [(5000, 5000), (11000, 6000)]


def test_two_images_with_the_same_layers_are_saved_once(fp, tmp_path):
    saves = {'ns/a:1': make_save(BASE), 'ns/b:1': make_save(BASE)}
    report = fp.measure(list(saves), docker_bin=fake_docker(tmp_path, saves), timeout=30)
    assert len(saves_run(tmp_path)) == 1
    assert [i.size for i in report.images] == [5000, 5000]


@pytest.mark.parametrize(
    'row', ['{id}\tmany\n', '{id}\t-5\n', '{id}\n', '{id}\t4', 'sha256:ab\t1000\n'],
    ids=['not a number', 'negative', 'no size', 'cut off', 'not a diff id'],
)  # fmt: skip
def test_a_damaged_cache_row_is_measured_again_not_believed(fp, tmp_path, row):
    cache = tmp_path / 'layers.tsv'
    cache.write_text(row.format(id=diff_id('py')))
    docker = fake_docker(tmp_path, {'ns/a:1': make_save(BASE)})
    for wanted in (['ns/a:1'], []):
        report = fp.measure(['ns/a:1'], docker_bin=docker, timeout=30, layer_cache=cache)
        assert saves_run(tmp_path) == wanted
        assert report.images[0].layers == [(diff_id('os'), 1000), (diff_id('py'), 4000)]


def test_a_failed_save_records_nothing(fp, tmp_path):
    cache = tmp_path / 'layers.tsv'
    docker = fake_docker(tmp_path, {'ns/a:1': make_save(BASE)})
    (tmp_path / 'saves' / 'ns_a_1').write_bytes(b'')
    with pytest.raises(fp.FootprintError, match=r'ns/a:1'):
        fp.measure(['ns/a:1'], docker_bin=docker, timeout=30, layer_cache=cache)
    assert not cache.exists()


def test_cli_prints_a_table_and_json(fp, tmp_path):
    docker = fake_docker(tmp_path, {'ns/a:1': make_save([('x', 10)])})
    run = subprocess.run(
        [sys.executable, str(MODULE_PATH), '--docker-bin', docker, '--json', 'ns/a:1'],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    assert out['distinct_bytes'] == 10
    assert out['images'][0]['ref'] == 'ns/a:1'
    text = subprocess.run(
        [sys.executable, str(MODULE_PATH), '--docker-bin', docker, 'ns/a:1'],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert 'ns/a:1' in text.stdout
    assert 'distinct' in text.stdout


# ── install profiles: the image list of `docker compose config --images` ─────────────────────

COMPOSE_IMAGES = """\
op-local/openprocessor:0.6.0-s
op-local/openprocessor-server:0.6.0-s
op-local/openprocessor:0.6.0-s
op-local/cropwright:0.6.0-s
pgvector/pgvector:pg18
op-local/openprocessor-export:0.6.0-s
"""


def test_image_names_come_from_the_shared_image_table(fp):
    names = fp.image_names()
    assert names['api'] == 'openprocessor'
    assert names['export'] == 'openprocessor-export'


def test_compose_output_becomes_our_images_once_each_and_the_third_party_beside(fp):
    ours, other = fp.split_images(COMPOSE_IMAGES, fp.image_names())
    assert ours == {
        'api': 'op-local/openprocessor:0.6.0-s',
        'server': 'op-local/openprocessor-server:0.6.0-s',
        'cropwright': 'op-local/cropwright:0.6.0-s',
        'export': 'op-local/openprocessor-export:0.6.0-s',
    }
    assert other == ['pgvector/pgvector:pg18']


def test_a_profile_asks_compose_for_its_tier_set_under_the_footprint_project(fp, tmp_path):
    log = tmp_path / 'argv'
    docker = tmp_path / 'docker'
    docker.write_text(
        f'#!/bin/bash\necho "$@" > {log}\necho "$OP_IMAGE_REPO $OP_IMAGE_TAG" >> {log}\n'
        f"printf '%s' '{COMPOSE_IMAGES}'\n"
    )
    docker.chmod(0o755)
    out = fp.compose_images(
        'library-only', docker_bin=str(docker), namespace='op-local', tag='0.6.0-s'
    )
    assert out == COMPOSE_IMAGES
    argv, env = log.read_text().splitlines()
    assert argv.startswith('compose -p s-footprint -f docker-compose.yml')
    assert argv.endswith('config --images')
    for name in ('cropwright', 'render', 'setup'):
        assert f'--profile {name}' in argv
    assert '--profile curation' not in argv
    assert env == 'op-local 0.6.0-s'


def test_the_full_profile_enables_every_profile(fp, tmp_path):
    log = tmp_path / 'argv'
    docker = tmp_path / 'docker'
    docker.write_text(f'#!/bin/bash\necho "$@" > {log}\n')
    docker.chmod(0o755)
    fp.compose_images('full', docker_bin=str(docker), namespace='op-local', tag='t')
    assert '--profile *' in log.read_text()


def test_an_unknown_profile_is_refused(fp):
    with pytest.raises(fp.FootprintError, match='nope'):
        fp.compose_images('nope', docker_bin='docker', namespace='x', tag='t')


# ── pulled (compressed) sizes from a registry's manifests ────────────────────────────────────


@pytest.fixture
def registry():
    """A tiny HTTP registry: one image whose manifest and config blob are served."""
    import http.server
    import threading

    layers = [('a', 700), ('b', 900)]
    config = {'rootfs': {'diff_ids': [diff_id(n) for n, _ in layers]}}
    cfg = json.dumps(config).encode()
    cfg_digest = 'sha256:' + hashlib.sha256(cfg).hexdigest()
    manifest = {
        'schemaVersion': 2,
        'mediaType': 'application/vnd.oci.image.manifest.v1+json',
        'config': {'digest': cfg_digest, 'size': len(cfg)},
        'layers': [{'digest': 'sha256:' + c * 64, 'size': s} for c, s in (('1', 300), ('2', 400))],
    }
    index = {
        'schemaVersion': 2,
        'mediaType': 'application/vnd.oci.image.index.v1+json',
        'manifests': [
            {
                'digest': 'sha256:' + 'e' * 64,
                'platform': {'os': 'linux', 'architecture': 'amd64'},
            }
        ],
    }
    seen: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            routes = {
                '/v2/op-local/openprocessor/manifests/1': index,
                '/v2/op-local/openprocessor/manifests/sha256:' + 'e' * 64: manifest,
            }
            if self.path in routes:
                body = json.dumps(routes[self.path]).encode()
            elif self.path == f'/v2/op-local/openprocessor/blobs/{cfg_digest}':
                body = cfg
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f'127.0.0.1:{server.server_port}', seen
    server.shutdown()


def test_registry_sizes_map_compressed_layers_to_diff_ids_through_the_index(fp, registry):
    host, _ = registry
    sizes = fp.registry_sizes(host, 'op-local/openprocessor:1', timeout=10)
    assert sizes == {diff_id('a'): 300, diff_id('b'): 400}


def test_a_ref_with_a_registry_host_is_looked_up_by_its_path(fp, registry):
    host, seen = registry
    fp.registry_sizes(host, 'someother.example:5000/op-local/openprocessor:1', timeout=10)
    assert seen[0] == '/v2/op-local/openprocessor/manifests/1'


def test_a_missing_manifest_is_an_error_naming_the_image(fp, registry):
    host, _ = registry
    with pytest.raises(fp.FootprintError, match='op-local/nothing:1'):
        fp.registry_sizes(host, 'op-local/nothing:1', timeout=10)


def test_measure_adds_distinct_compressed_bytes_when_sizes_are_given(fp, tmp_path):
    base = [('os', 1000), ('py', 4000)]
    docker = fake_docker(
        tmp_path,
        {'ns/api:1': make_save([*base, ('app', 200)]), 'ns/ml:1': make_save([*base, ('t', 6000)])},
    )
    compressed = {
        diff_id('os'): 400,
        diff_id('py'): 1500,
        diff_id('app'): 90,
        diff_id('t'): 2500,
    }
    report = fp.measure(
        ['ns/api:1', 'ns/ml:1'], docker_bin=docker, timeout=30, compressed=compressed
    )
    assert [i.compressed for i in report.images] == [1990, 4400]
    assert [i.compressed_new for i in report.images] == [1990, 2500]
    assert report.compressed_distinct == 4490


def test_cli_profile_totals_count_shared_layers_once(fp, tmp_path):
    base = [('os', 1000), ('py', 4000)]
    store = tmp_path / 'saves'
    store.mkdir()
    for ref, layers in {
        'op-local/openprocessor:0.6.0-s': [*base, ('app', 200)],
        'op-local/openprocessor-export:0.6.0-s': [*base, ('t', 6000)],
    }.items():
        path = store / ref.replace('/', '_').replace(':', '_')
        path.write_bytes(make_save(layers))
        path.with_name(path.name + '.ids').write_text(json.dumps([diff_id(n) for n, _ in layers]))
    docker = tmp_path / 'docker'
    docker.write_text(
        '#!/bin/bash\n'
        'if [[ "$1" == compose ]]; then\n'
        '  printf "op-local/openprocessor:0.6.0-s\\nop-local/openprocessor-export:0.6.0-s\\npgvector/pgvector:pg18\\n"\n'
        'elif [[ "$1" == image ]]; then cat "'
        + str(store)
        + '/$(echo "${@: -1}" | tr "/:" "__").ids"\n'
        'else cat "' + str(store) + '/$(echo "$2" | tr "/:" "__")"; fi\n'
    )
    docker.chmod(0o755)
    run = subprocess.run(
        [sys.executable, str(MODULE_PATH), '--docker-bin', str(docker), '--json',
         '--profile', 'library-only', '--tag-suffix', '-s'],
        capture_output=True, text=True, check=False, timeout=60,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    assert out['profiles']['library-only']['distinct_bytes'] == 11200
    assert 'pgvector/pgvector:pg18' in run.stderr


# ── size budgets ─────────────────────────────────────────────────────────────────────────────

BUDGETS = """\
# key  parent  max_bytes
api\t-\t6000
ml\tapi\t6500
"""


def _two_images(fp, tmp_path):
    base = [('os', 1000), ('py', 4000)]
    docker = fake_docker(
        tmp_path,
        {
            'ns/api:1': make_save([*base, ('app', 200)]),
            'ns/ml:1': make_save([*base, ('torch', 6000)]),
        },
    )
    return fp.measure(['ns/api:1', 'ns/ml:1'], docker_bin=docker, timeout=30)


def test_budgets_file_rows_are_parsed_and_comments_skipped(fp, tmp_path):
    f = tmp_path / 'b.tsv'
    f.write_text(BUDGETS)
    assert fp.load_budgets(f) == {'api': (None, 6000), 'ml': ('api', 6500)}


@pytest.mark.parametrize(
    'row', ['api\t-', 'api\t-\tlots', 'api\t-\t-5', 'api\t-\t1\nml\t-\t2\napi\t-\t3']
)
def test_a_malformed_budgets_file_is_refused(fp, tmp_path, row):
    f = tmp_path / 'b.tsv'
    f.write_text(row + '\n')
    with pytest.raises(fp.FootprintError):
        fp.load_budgets(f)


def test_an_image_within_its_budgets_passes_and_over_parent_counts_only_new_bytes(fp, tmp_path):
    report = _two_images(fp, tmp_path)
    # ml is 11000 bytes in all but only 6000 over api
    assert (
        fp.check_budgets(
            report, {'ns/api:1': 'api', 'ns/ml:1': 'ml'}, {'api': (None, 6000), 'ml': ('api', 6500)}
        )
        == []
    )


def test_an_image_over_its_budget_is_named(fp, tmp_path):
    report = _two_images(fp, tmp_path)
    breaches = fp.check_budgets(
        report, {'ns/api:1': 'api', 'ns/ml:1': 'ml'}, {'api': (None, 5000), 'ml': ('api', 5999)}
    )
    assert len(breaches) == 2
    assert 'api' in breaches[0]
    assert '5200' in breaches[0]
    assert 'ml' in breaches[1]
    assert 'over api' in breaches[1]
    assert '6000' in breaches[1]


def test_an_image_without_a_budget_row_is_a_breach_not_a_pass(fp, tmp_path):
    report = _two_images(fp, tmp_path)
    breaches = fp.check_budgets(report, {'ns/api:1': 'api', 'ns/ml:1': 'ml'}, {'api': (None, 6000)})
    assert any('ml' in b and 'no budget' in b for b in breaches)


def test_a_parent_that_was_not_measured_is_an_error(fp, tmp_path):
    docker = fake_docker(tmp_path, {'ns/ml:1': make_save([('os', 1000), ('torch', 6000)])})
    report = fp.measure(['ns/ml:1'], docker_bin=docker, timeout=30)
    with pytest.raises(fp.FootprintError, match='parent'):
        fp.check_budgets(report, {'ns/ml:1': 'ml'}, {'ml': ('api', 9999)})


def test_cli_exits_one_naming_the_image_over_budget(fp, tmp_path):
    docker = fake_docker(tmp_path, {'ns/api:1': make_save([('os', 1000), ('app', 200)])})
    budgets = tmp_path / 'b.tsv'
    budgets.write_text('api\t-\t1100\n')
    run = subprocess.run(
        [
            sys.executable,
            str(MODULE_PATH),
            '--docker-bin',
            docker,
            '--budgets',
            str(budgets),
            'api=ns/api:1',
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert run.returncode == 1
    assert 'api' in run.stderr
    assert '1200' in run.stderr
    ok = tmp_path / 'ok.tsv'
    ok.write_text('api\t-\t1200\n')
    run = subprocess.run(
        [
            sys.executable,
            str(MODULE_PATH),
            '--docker-bin',
            docker,
            '--budgets',
            str(ok),
            'api=ns/api:1',
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr


def test_the_shipped_budgets_cover_every_image_of_the_table(fp):
    budgets = fp.load_budgets(MODULE_PATH.parent / 'image_budgets.tsv')
    assert set(budgets) == set(fp.image_names())
    for key, (parent, limit) in budgets.items():
        assert limit > 0
        assert parent is None or parent in budgets, key
        assert parent != key


def test_the_segmenter_bar_is_its_own_image_and_no_frame_engine_image_has_one(fp):
    """The segmenter is its own Rust image (docker/segmenter/Dockerfile, no ML layer under it): measured
    679,674,356 bytes, with the bar about 10% above; the frame engine is gone, so it has no bar."""
    budgets = fp.load_budgets(MODULE_PATH.parent / 'image_budgets.tsv')
    assert budgets['segmenter'] == (None, 748_000_000)
    assert 'triton' not in budgets
