"""The read-only model store (``OP_MODEL_STORE_DIR``) in the export scripts: the publishers' files and a
supplied detector are read from its mount, a file it lacks is refused by its name on the host with no download,
and nothing is written there.

No network and no mount: the read-only folder is one ``os.access`` answers "not writable" for, as it does for
a read-only bind.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'export'))

model_store = importlib.import_module('model_store')
sf = importlib.import_module('source_fetch')
iw = importlib.import_module('install_weights')
ms = importlib.import_module('model_sources')

PAYLOAD = b'the published bytes'
SHA = hashlib.sha256(PAYLOAD).hexdigest()


def _defaults(env: dict[str, str]) -> list[str]:
    """Where each export script looks for the publishers' files, in a process of its own (the folder is read
    at import)."""
    code = (
        'import argparse, fused_onnx, install_weights, pe_quantize\n'
        'from trt import build_engines\n'
        'print(install_weights.DEFAULT_SOURCE_DIR)\n'
        'print(build_engines.DEFAULT_SOURCE_DIR)\n'
        'print(fused_onnx.YOLO26_SMALL_PT)\n'
        # its parser is made inside main, which then needs a repository: stop at the parsed default
        'def show(parser, argv=None):\n'
        "    print(parser.get_default('source_dir'))\n"
        '    raise SystemExit(0)\n'
        'argparse.ArgumentParser.parse_args = show\n'
        'pe_quantize.main([])\n'
    )
    done = subprocess.run(
        [sys.executable, '-c', code],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
        cwd=ROOT / 'export',
        env={**os.environ, 'PYTHONPATH': f'{ROOT / "export"}{os.pathsep}{ROOT}', **env},
    )
    return done.stdout.split()


@pytest.mark.parametrize(
    ('store', 'folder'), [('', '/app/pytorch_models'), ('/srv/store', '/app/model_sources')]
)
def test_every_script_reads_the_publisher_files_from_the_same_folder(
    store: str, folder: str
) -> None:
    assert _defaults({'OP_MODEL_STORE_DIR': store}) == [
        folder,
        folder,
        f'{folder}/yolo26s.pt',
        folder,
    ]


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A set store mounted at ``<tmp>/model_sources``, which nothing can write."""
    mount = tmp_path / 'model_sources'
    mount.mkdir()
    real = os.access

    def access(path: Any, mode: int, **kwargs: Any) -> bool:
        if mode == os.W_OK and Path(path).is_relative_to(mount):
            return False
        return real(path, mode, **kwargs)

    monkeypatch.setattr(os, 'access', access)
    monkeypatch.setattr(model_store, 'STORE', '/srv/store')
    monkeypatch.setattr(model_store, 'MOUNT', mount)
    return mount


def _no_network(url: str, start: int) -> None:
    raise AssertionError(f'the network was asked for {url}')


@pytest.mark.parametrize(
    ('held', 'why'), [(None, 'is not there'), (b'older', 'is not the pinned file')]
)
def test_a_file_the_store_lacks_is_refused_by_name_and_nothing_is_fetched_or_removed(
    store: Path, monkeypatch: pytest.MonkeyPatch, held: bytes | None, why: str
) -> None:
    if held is not None:
        (store / 'model.bin').write_bytes(held)
    monkeypatch.setattr(sf, '_stream', _no_network)
    source = sf.SourceFile('model.bin', ('https://publisher.test/model.bin',), SHA)

    with pytest.raises(sf.SourceError) as refused:
        sf.fetch(source, store)

    text = str(refused.value)
    assert f'/srv/store/pytorch_models/model.bin {why}' in text
    assert SHA in text
    assert 'read-only' in text
    assert sorted(p.name for p in store.iterdir()) == ([] if held is None else ['model.bin'])


def test_a_file_the_store_holds_is_taken_from_it(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (store / 'model.bin').write_bytes(PAYLOAD)
    monkeypatch.setattr(sf, '_stream', _no_network)
    source = sf.SourceFile('model.bin', ('https://publisher.test/model.bin',), SHA)
    assert sf.fetch(source, store) == store / 'model.bin'


def test_a_detector_to_supply_is_asked_for_in_the_store(store: Path, tmp_path: Path) -> None:
    recipe = ms.recipe_of(ms.SUPPLIED_DETECTOR)
    with pytest.raises(iw.UnavailableError) as refused:
        iw.install_recipe(recipe, [ms.SUPPLIED_DETECTOR], tmp_path / 'models', store)
    assert '/srv/store/pytorch_models/plate_detector/plate_detector.pt' in str(refused.value)


@pytest.mark.parametrize(
    ('model', 'file'),
    [
        ('plate_detector', '/srv/store/pytorch_models/plate_detector/plate_detector.pt'),
        ('yolo26_small_trt', 'is not in /srv/store/pytorch_models'),
    ],
)
def test_an_engine_build_names_the_store_for_a_checkpoint_it_lacks(
    store: Path, tmp_path: Path, model: str, file: str
) -> None:
    be = importlib.import_module('trt.build_engines')
    with pytest.raises(be.BuildError) as refused:
        be.source_checkpoint(model, tmp_path / '1', store, 'a' * 64)
    assert file in str(refused.value)


def test_a_folder_outside_the_store_is_shown_as_it_is(store: Path, tmp_path: Path) -> None:
    assert model_store.shown(tmp_path / 'x.pt') == str(tmp_path / 'x.pt')
