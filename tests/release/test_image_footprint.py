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


def fake_docker(tmp_path: Path, saves: dict[str, bytes]) -> str:
    """A `docker` executable whose `save REF` prints the recorded tar of REF."""
    store = tmp_path / 'saves'
    store.mkdir()
    for ref, data in saves.items():
        (store / ref.replace('/', '_').replace(':', '_')).write_bytes(data)
    script = tmp_path / 'docker'
    script.write_text(
        '#!/bin/bash\n'
        'if [[ "$1" == save ]]; then\n'
        f'  f="{store}/$(echo "$2" | tr "/:" "__")"\n'
        '  [[ -f "$f" ]] || { echo "no such image: $2" >&2; exit 1; }\n'
        '  cat "$f"\n'
        'else exit 9; fi\n'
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
