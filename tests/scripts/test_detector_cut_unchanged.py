"""detector_cut_unchanged: the export's cut of each detector against the digest its installed engine records.

Everything runs for real on a tiny synthetic YOLO26: the converter writes and proves the model folder, and the check
exports it with Ultralytics on the CPU, cuts it and proves the cut. Only the installed engine is written by hand: its
``engine.json``, the file the check reads. No TensorRT, no GPU, no real checkpoint.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'export'))
sys.path.insert(0, str(ROOT / 'tests' / 'export'))

from trt import engine_key as ek
from trt.sources import yolo as yolo_source
from weights import common, yolo
from yolo_tiny import SIZE, save, synthetic

from scripts.validation import detector_cut_unchanged as tool
from tests.fixtures.timeout_budgets import LONG_BUDGET_S


# each test converts or exports a real model, as tests/export does (tests/fixtures/timeout_budgets.py)
pytestmark = pytest.mark.timeout(LONG_BUDGET_S)

MODEL = 'yolo26_small_trt'  # the shipped detector whose recipe names ``yolo26s.pt``
OTHER = 'yolov11_small_trt_end2end'
SCRIPT = ROOT / 'scripts' / 'validation' / 'detector_cut_unchanged.py'
ELSEWHERE = 'f' * 64


def _images() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(5)
    blocks = {i: rng.random((1, 3, 8, 8), dtype=np.float32) ** i for i in (1, 2)}
    return {
        f'img{i}': np.kron(b, np.ones((1, 1, SIZE // 8, SIZE // 8), np.float32))
        for i, b in blocks.items()
    }


@pytest.fixture(scope='module')
def installed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """A model repository with one converted detector, its checkpoint, and the digest of its cut."""
    root = tmp_path_factory.mktemp('install')
    checkpoint = root / 'pytorch_models' / 'yolo26s.pt'
    checkpoint.parent.mkdir()
    save(synthetic('yolo26n.yaml'), checkpoint)
    src = yolo.load_pt(checkpoint, 'https://example.test/synthetic.pt')
    folder = root / 'models' / MODEL / '1'
    yolo.convert(src, folder, MODEL, 1)
    yolo.verify(folder, src, MODEL, 1, _images())
    prepared = yolo_source.prepare(folder, checkpoint, root / 'first', [(SIZE, SIZE)])
    return root, prepared.onnx_sha256


@pytest.fixture
def repository(installed: tuple[Path, str], tmp_path: Path) -> Path:
    root, _ = installed
    shutil.copytree(root / 'models', tmp_path / 'models')
    shutil.copytree(root / 'pytorch_models', tmp_path / 'pytorch_models')
    return tmp_path


def engine(repository: Path, onnx_sha256: str, key: str = '0' * 16, **weights: str) -> Path:
    """An installed engine of the model: an ``engine.json`` the strict reader accepts."""
    folder = repository / 'models' / MODEL / '1'
    manifest = common.load_manifest(folder)
    record = ek.EngineJson.model_validate(
        {
            'model': MODEL,
            'version': 1,
            'family': 'yolo',
            'source_sha256': weights.get('source_sha256', manifest.source.sha256),
            'onnx_sha256': onnx_sha256,
            'model_json_sha256': '1' * 64,
            'safetensors_sha256': weights.get('safetensors_sha256', manifest.file.sha256),
            'trt': {'version': '11.5.0.63', 'lib_version': 110500, 'cuda': 'cu13'},
            'card': {'compute_capability': '8.6', 'name': 'a card'},
            'build': {
                'precision': 'fp32',
                'tf32': True,
                'autocast': None,
                'optimization_level': 3,
                'recipe': ek.RECIPE_VERSION,
                'calibration_sha256': None,
                'tool': '2' * 64,
            },
            'io': {
                'inputs': [
                    {'name': 'images', 'dtype': 'uint8', 'shape': [-1, 3, -1, -1], 'layout': 'nchw'}
                ],
                'outputs': [
                    {
                        'name': 'box_rows',
                        'dtype': 'float32',
                        'shape': [-1, -1, 4],
                        'layout': 'nrc',
                        'role': 'box',
                        'levels': [8],
                        'sources': ['a'],
                    }
                ],
            },
            'cut': [],
            'profiles': [
                {
                    'shape_min': [64, 64],
                    'shape_opt': [64, 64],
                    'shape_max': [64, 64],
                    'min': 1,
                    'opt': 1,
                    'max': 1,
                    'device_memory_bytes': 0,
                    'outputs': [],
                }
            ],
            'plan_sha256': '3' * 64,
            'plan_bytes': 1,
            'weights_bytes': 0,
            'built_at': '2026-12-01T00:00:00Z',
        }
    )
    target = folder / 'trt' / key
    target.mkdir(parents=True)
    (target / ek.ENGINE_JSON).write_text(ek.render(record), encoding='utf-8')
    return target


def run(repository: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> tuple[int, str]:
    code = tool.main(
        [
            *('--models-dir', str(repository / 'models')),
            *('--sources-dir', str(repository / 'pytorch_models')),
            *('--work', str(repository / 'scratch')),
            *extra,
        ]
    )
    return code, capsys.readouterr().out


def test_a_cut_made_again_equals_the_digest_the_engine_records(
    installed: tuple[Path, str], repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second export and cut in another folder gives the same bytes: without that the check could say nothing."""
    engine(repository, installed[1])
    code, out = run(repository, capsys, '--model', MODEL)
    assert f'{MODEL}/1: equal' in out
    assert code == 0
    assert not list((repository / 'scratch').glob('*')), 'the scratch folder is emptied'


def test_one_engine_with_another_digest_is_different(
    installed: tuple[Path, str], repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine(repository, installed[1], key='a' * 16)
    engine(repository, ELSEWHERE, key='b' * 16)
    code, out = run(repository, capsys, '--model', MODEL)
    assert f'{MODEL}/1: different' in out
    assert 'b' * 16 in out
    assert ELSEWHERE[:16] in out
    assert code == 1


def test_an_engine_of_other_weights_is_not_the_installed_one(
    installed: tuple[Path, str], repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine(repository, installed[1], safetensors_sha256=ELSEWHERE)
    engine(repository, installed[1], key='c' * 16, source_sha256=ELSEWHERE)
    code, out = run(repository, capsys, '--model', MODEL)
    assert f'{MODEL}/1: not installed' in out
    assert code == 1


def test_a_detector_that_is_not_installed_fails_the_run_beside_an_equal_one(
    installed: tuple[Path, str], repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine(repository, installed[1])
    code, out = run(repository, capsys)
    assert f'{MODEL}/1: equal' in out
    assert f'{OTHER}: not installed' in out
    assert 'plate_detector' not in out, (
        'the supplied detector is checked only where one is installed'
    )
    assert code == 1


def test_an_engine_that_cannot_be_read_is_reported_and_not_counted(
    installed: tuple[Path, str], repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = repository / 'models' / MODEL / '1' / 'trt' / ('d' * 16)
    broken.mkdir(parents=True)
    (broken / ek.ENGINE_JSON).write_text('{', encoding='utf-8')
    code, out = run(repository, capsys, '--model', MODEL)
    assert f'{MODEL}/1: not installed' in out
    assert 'd' * 16 in out
    assert 'not JSON' in out
    assert code == 1


def test_a_cut_that_cannot_be_made_is_an_error_and_never_equal(
    installed: tuple[Path, str], repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine(repository, installed[1])
    (repository / 'pytorch_models' / 'yolo26s.pt').unlink()
    code, out = run(repository, capsys, '--model', MODEL)
    assert f'{MODEL}/1: error' in out
    assert 'source checkpoint' in out
    assert code == 1


def test_the_shipped_detectors_are_the_codes_own_list(tmp_path: Path) -> None:
    assert tool.shipped_detectors(tmp_path) == [MODEL, OTHER]
    supplied = tmp_path / 'plate_detector' / '1'
    supplied.mkdir(parents=True)
    (supplied / common.MANIFEST_FILE).write_text('{}', encoding='utf-8')
    assert tool.shipped_detectors(tmp_path) == ['plate_detector', MODEL, OTHER]


def test_the_code_root_of_a_script_mounted_alone_is_the_images(tmp_path: Path) -> None:
    """The runbook mounts scripts/validation at /tools in the export image, whose code is under /app."""
    image = tmp_path / 'app'
    (image / 'export' / 'trt' / 'sources').mkdir(parents=True)
    (image / 'export' / 'trt' / 'sources' / 'yolo.py').write_text('', encoding='utf-8')
    assert tool.code_root(Path('/tools/detector_cut_unchanged.py'), image=image) == image
    assert tool.code_root(SCRIPT, image=image) == ROOT
    with pytest.raises(SystemExit, match='export code'):
        tool.code_root(Path('/tools/detector_cut_unchanged.py'), image=tmp_path / 'nothing')


def test_help_names_every_option() -> None:
    done = subprocess.run(
        [sys.executable, str(SCRIPT), '--help'],
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    options: Any = ('--models-dir', '--sources-dir', '--work', '--model')
    assert all(option in done.stdout for option in options)
