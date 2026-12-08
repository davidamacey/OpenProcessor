"""scripts/release/publish_onnx_assets.py: the ONNX release-asset set of the default models, built locally.

No network and no GPU: a fake source tree holds small files at the paths the installer's export steps
write, and the publisher copies them with a manifest, SHA256SUMS and each model's licence text beside them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / 'scripts' / 'release' / 'publish_onnx_assets.py'

DEFAULT_ASSETS = {
    'pe_image_encoder',
    'pe_crop_encoder',
    'pe_text_encoder',
    'yolov11_small_end2end',
    'yolo26_small_end2end',
    'ppocrv6_det_medium',
    'ppocrv6_rec_medium',
    'scrfd_10g_bnkps',
    'arcface_w600k_r50',
    'identity_text_detector',
}


def _load():
    spec = importlib.util.spec_from_file_location('publish_onnx_assets', MODULE_PATH)
    assert spec
    assert spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules['publish_onnx_assets'] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def pub():
    return _load()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def source(pub, tmp_path: Path) -> Path:
    """Every file the table reads, as a few bytes of its own."""
    root = tmp_path / 'src'
    for asset in pub.ASSETS:
        for rel in (asset.onnx, *(e.source for e in asset.extras if e.source)):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(f'fake {rel}'.encode())
    return root


def test_the_table_is_the_default_models_and_the_plate_detector(pub) -> None:
    assert {a.name for a in pub.ASSETS} == DEFAULT_ASSETS


def test_a_run_writes_every_model_with_checksums_and_licence_texts(
    pub, source: Path, tmp_path: Path
) -> None:
    out = tmp_path / 'out'
    pub.publish(source, out, release='9.9.9')

    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['release'] == '9.9.9'
    assert {m['name'] for m in manifest['models']} == DEFAULT_ASSETS
    for model in manifest['models']:
        onnx = out / model['file']
        assert model['sha256'] == sha256(onnx)
        assert model['bytes'] == onnx.stat().st_size
        licence = out / model['license']['text_file']
        assert licence.stat().st_size > 100
        assert (out / model['license']['notice_file']).read_text().strip()
        assert model['license']['id']

    sums: dict[str, str] = {}
    for line in (out / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        sums[name] = digest
    assert set(sums) == {p.name for p in out.iterdir()} - {'SHA256SUMS'}
    assert all(sha256(out / name) == digest for name, digest in sums.items())


def test_the_detector_ships_its_model_card_and_the_training_attribution(
    pub, source: Path, tmp_path: Path
) -> None:
    out = tmp_path / 'out'
    pub.publish(source, out, release='9.9.9')
    files = {p.name for p in out.iterdir()}
    assert {
        'identity_text_detector.MODEL_CARD.md',
        'identity_text_detector.ATTRIBUTION.csv',
    } <= files
    card = (out / 'identity_text_detector.MODEL_CARD.md').read_text()
    assert 'not** for surveillance' in card


def test_licence_families_are_the_decided_ones(pub, source: Path, tmp_path: Path) -> None:
    out = tmp_path / 'out'
    pub.publish(source, out, release='9.9.9')
    by_name = {
        m['name']: m['license']['id']
        for m in json.loads((out / 'manifest.json').read_text())['models']
    }
    assert by_name['pe_image_encoder'] == 'Apache-2.0'
    assert by_name['ppocrv6_rec_medium'] == 'Apache-2.0'
    assert by_name['yolov11_small_end2end'] == 'AGPL-3.0'
    assert by_name['yolo26_small_end2end'] == 'AGPL-3.0'
    assert by_name['identity_text_detector'] == 'AGPL-3.0'
    assert by_name['scrfd_10g_bnkps'] == 'InsightFace-weights'
    notice = (out / 'arcface_w600k_r50.LICENSE.txt').read_text()
    assert 'NON-COMMERCIAL RESEARCH USE ONLY' in notice


def test_a_missing_source_file_is_refused_and_nothing_is_written(
    pub, source: Path, tmp_path: Path
) -> None:
    (source / 'pytorch_models' / 'scrfd_10g_bnkps.onnx').unlink()
    out = tmp_path / 'out'
    with pytest.raises(pub.PublishError, match=r'scrfd_10g_bnkps\.onnx'):
        pub.publish(source, out, release='9.9.9')
    assert not out.exists()


def test_a_non_empty_output_folder_is_refused(pub, source: Path, tmp_path: Path) -> None:
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'stale.onnx').write_bytes(b'x')
    with pytest.raises(pub.PublishError, match='not empty'):
        pub.publish(source, out, release='9.9.9')
    assert [p.name for p in out.iterdir()] == ['stale.onnx']


def test_only_publishes_a_subset_and_refuses_an_unknown_name(
    pub, source: Path, tmp_path: Path
) -> None:
    out = tmp_path / 'out'
    pub.publish(source, out, release='9.9.9', only=['identity_text_detector'])
    names = [m['name'] for m in json.loads((out / 'manifest.json').read_text())['models']]
    assert names == ['identity_text_detector']
    with pytest.raises(pub.PublishError, match='no_such_model'):
        pub.publish(source, tmp_path / 'out2', release='9.9.9', only=['no_such_model'])


def test_verify_accepts_a_good_set_and_names_a_tampered_file(
    pub, source: Path, tmp_path: Path
) -> None:
    out = tmp_path / 'out'
    pub.publish(source, out, release='9.9.9')
    assert pub.verify(out) == []
    (out / 'pe_image_encoder.onnx').write_bytes(b'tampered')
    problems = pub.verify(out)
    assert any('pe_image_encoder.onnx' in p for p in problems)


def test_the_table_covers_every_onnx_of_the_default_install_groups(pub) -> None:
    """``scripts/lib/model_groups.sh`` names the ONNX each default group builds its engines from; the
    publisher must carry each one, or a first boot would have to export it."""
    script = (
        'source scripts/lib/model_groups.sh; '
        'for g in "${MODEL_SETUP_ALL_GROUPS[@]}"; do model_setup_group_engines "$g"; done'
    )
    out = subprocess.run(
        ['bash', '-c', script], cwd=ROOT, capture_output=True, text=True, check=True, timeout=30
    ).stdout
    wanted = {line.split('\t')[1] for line in out.splitlines() if line}
    # The MobileCLIP encoders are an opt-in encoder under a research-only licence: never an asset.
    wanted = {p for p in wanted if 'mobileclip' not in p}
    # The plate reader's weights carry no licence from their publisher: the install fetches them from the
    # publisher, pinned by SHA-256 (export/export_identity_text_reader.py), and we never republish them.
    wanted = {p for p in wanted if not p.startswith('pytorch_models/identity_text/')}
    published = {a.onnx for a in pub.ASSETS}
    assert wanted <= published, sorted(wanted - published)


def test_verify_names_a_model_the_set_does_not_carry(pub, source: Path, tmp_path: Path) -> None:
    """A bundle built from a partial set must fail: the default install needs every model."""
    out = tmp_path / 'out'
    pub.publish(source, out, release='9.9.9', only=['identity_text_detector'])
    problems = pub.verify(out)
    assert any('pe_image_encoder' in p and 'not in the set' in p for p in problems)
    assert pub.verify(out, only=['identity_text_detector']) == []


def test_verify_on_the_command_line_fails_for_a_partial_set(
    pub, source: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / 'out'
    pub.publish(source, out, release='9.9.9', only=['identity_text_detector'])
    assert pub.main(['--verify', str(out)]) == 1
    assert 'pe_image_encoder' in capsys.readouterr().err
    assert pub.main(['--verify', str(out), '--only', 'identity_text_detector']) == 0


def test_yolo26_ships_its_labels_beside_the_graph(pub, source: Path, tmp_path: Path) -> None:
    """The video group writes the graph and its class list together; one without the other is no model."""
    out = tmp_path / 'out'
    pub.publish(source, out, release='9.9.9', only=['yolo26_small_end2end'])
    assert {p.name for p in out.iterdir()} >= {
        'yolo26_small_end2end.onnx',
        'yolo26_small_end2end.labels.txt',
        'yolo26_small_end2end.LICENSE.txt',
        'yolo26_small_end2end.NOTICE.txt',
    }
    notice = (out / 'yolo26_small_end2end.NOTICE.txt').read_text()
    assert 'YOLO26' in notice
    assert 'AGPL-3.0' in notice


def test_every_row_has_its_own_name_file_and_a_known_licence(pub) -> None:
    names = [a.name for a in pub.ASSETS]
    assert len(names) == len(set(names))
    assert len({a.onnx for a in pub.ASSETS}) == len(pub.ASSETS)
    assert {a.license_id for a in pub.ASSETS} <= set(pub.LICENSES)
    for licence_id, (_, text) in pub.LICENSES.items():
        assert (ROOT / text).stat().st_size > 100, licence_id


def test_the_table_names_the_yolo_and_face_files_of_the_export_steps(pub) -> None:
    """The names of the table are the Triton model names ``export/`` and ``models/`` use, so a mirror of
    the set can be matched to a model without a lookup file."""
    published = {a.onnx for a in pub.ASSETS}
    assert 'models/yolov11_small_end2end/1/model.onnx' in published
    assert 'pytorch_models/video/yolo26_small/model.fp32.onnx' in published
    assert {
        'pytorch_models/scrfd_10g_bnkps.onnx',
        'pytorch_models/arcface_w600k_r50.onnx',
    } <= published


def test_every_manifest_row_is_complete_and_the_installer_fetch_accepts_it(
    pub, source: Path, tmp_path: Path
) -> None:
    """A row is the name, the origin, the licence, the SHA-256 and the size of one model, and
    ``export/onnx_assets.fetch`` (what the export scripts call) takes the file from the set by exactly
    those values: a row it refused would be a model a first boot could not install."""
    sys.path.insert(0, str(ROOT / 'export'))
    try:
        fetcher = importlib.import_module('onnx_assets')
    finally:
        sys.path.remove(str(ROOT / 'export'))
    out = tmp_path / 'out'
    pub.publish(source, out, release='9.9.9')
    rows = json.loads((out / 'manifest.json').read_text())['models']
    assert {r['name'] for r in rows} == DEFAULT_ASSETS
    for row in rows:
        assert row['origin'].strip()
        assert row['bytes'] > 0
        assert len(row['sha256']) == 64
        assert all(row['license'][k] for k in ('id', 'text_file', 'notice_file'))
        got = fetcher.fetch(
            row['file'], tmp_path / 'work' / row['file'], row['sha256'], source=str(out)
        )
        assert got.stat().st_size == row['bytes']
        with pytest.raises(fetcher.AssetError):
            fetcher.fetch(row['file'], tmp_path / 'bad' / row['file'], '0' * 64, source=str(out))


def test_every_row_names_a_product_the_attribution_file_credits(pub) -> None:
    """The notice a user is shown comes from ATTRIBUTION.md; a model released without an entry there
    would ship with no credit."""
    attribution = (ROOT / 'ATTRIBUTION.md').read_text(encoding='utf-8').lower()
    for asset in pub.ASSETS:
        product = asset.origin.split()[0].lower()
        assert product in attribution, f'{asset.name}: {asset.origin} is not in ATTRIBUTION.md'


def _converted(pub, source: Path, name: str, *, verified: bool = True) -> Path:
    """A converter's output folder for ``name`` under the source tree: tiny, real safetensors."""
    import numpy as np

    sys.path.insert(0, str(ROOT / 'export'))
    from weights import common, reference

    tensors = {'w': np.arange(6, dtype=np.float32).reshape(2, 3)}
    spec = common.ModelSpec(
        name=name,
        version=1,
        architecture='mlp',
        scale='n',
        input_shape=(1, 3),
        class_names=('a', 'b'),
        num_classes=2,
        tensor_shapes={'w': (2, 3)},
    )
    folder = source / pub.WEIGHTS_DIR / name
    common.write_model(
        folder,
        tensors,
        spec,
        common.SourceEntry(name='x.pt', url='https://example.test/x.pt', sha256='b' * 64),
        common.ConverterEntry(name='tiny', version='1'),
    )
    if verified:
        errors = reference.compare_modules({'m': tensors['w']}, {'m': tensors['w']})
        outputs = reference.compare_final_outputs(
            {'i1': tensors['w'], 'i2': tensors['w']}, {'i1': tensors['w'], 'i2': tensors['w']}
        )
        common.verify_model(folder, spec, module_errors=errors, output_errors=outputs)
    return folder


def test_verified_weights_are_published_next_to_the_onnx(pub, source: Path, tmp_path: Path) -> None:
    _converted(pub, source, 'scrfd_10g_bnkps')
    out = tmp_path / 'out'
    pub.publish(source, out, release='9.9.9', only=['scrfd_10g_bnkps'])
    assert {'scrfd_10g_bnkps.safetensors', 'scrfd_10g_bnkps.model.json'} <= {
        p.name for p in out.iterdir()
    }
    row = json.loads((out / 'manifest.json').read_text())['models'][0]
    assert row['weights']['sha256'] == sha256(out / 'scrfd_10g_bnkps.safetensors')
    assert pub.verify(out, only=['scrfd_10g_bnkps']) == []


def test_unverified_weights_are_refused(pub, source: Path, tmp_path: Path) -> None:
    _converted(pub, source, 'scrfd_10g_bnkps', verified=False)
    with pytest.raises(pub.PublishError, match='not publishable'):
        pub.publish(source, tmp_path / 'out', release='9.9.9', only=['scrfd_10g_bnkps'])
    assert not (tmp_path / 'out').exists()


def test_verify_names_weights_that_differ_from_their_model_json(
    pub, source: Path, tmp_path: Path
) -> None:
    _converted(pub, source, 'scrfd_10g_bnkps')
    out = tmp_path / 'out'
    pub.publish(source, out, release='9.9.9', only=['scrfd_10g_bnkps'])
    (out / 'scrfd_10g_bnkps.safetensors').write_bytes(b'tampered')
    problems = pub.verify(out, only=['scrfd_10g_bnkps'])
    assert any('scrfd_10g_bnkps.safetensors' in p for p in problems)
