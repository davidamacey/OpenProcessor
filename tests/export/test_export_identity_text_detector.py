"""The plate detector's export (``export/export_identity_text_detector.py``): the pinned asset, the head
and class checks and the shipped model directory. TensorRT is not needed (``--skip-tensorrt``)."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'export'))

exp = importlib.import_module('export_identity_text_detector')
LABELS = ROOT / 'models' / 'identity_text_detector' / 'labels.txt'
CLASS = LABELS.read_text().strip()
NAMES = repr({0: CLASS})


def _write_onnx(path: Path, *, out_dims: list[int | str], names: str) -> Path:
    import onnx
    from onnx import TensorProto, helper

    node = helper.make_node('Identity', ['images'], ['output0'])
    graph = helper.make_graph(
        [node],
        'g',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, ['batch', 3, 'h', 'w'])],
        [helper.make_tensor_value_info('output0', TensorProto.FLOAT, out_dims)],
    )
    model = helper.make_model(graph)
    model.metadata_props.add(key='names', value=names)
    onnx.save(model, str(path))
    return path


def test_the_model_directory_has_one_class_by_name_and_a_version() -> None:
    assert LABELS.read_text().count('\n') == 1  # one class, by name
    assert (ROOT / 'models' / 'identity_text_detector' / 'MODEL_VERSION').read_text().strip() == '1'


def test_the_published_file_name_is_the_one_the_export_fetches() -> None:
    text = (ROOT / 'scripts/release/publish_onnx_assets.py').read_text()
    assert f"'pytorch_models/{exp.MODEL_NAME}/{exp.ONNX_FILE}'" in text


def test_a_graph_with_the_fused_head_and_the_class_is_accepted(tmp_path: Path) -> None:
    onnx = _write_onnx(tmp_path / 'a.onnx', out_dims=['batch', 300, 6], names=NAMES)
    exp.check_onnx(onnx, LABELS)


def test_a_raw_one_to_many_head_is_refused(tmp_path: Path) -> None:
    onnx = _write_onnx(tmp_path / 'a.onnx', out_dims=['batch', 5, 8400], names=NAMES)
    with pytest.raises(ValueError, match='one-to-many'):
        exp.check_onnx(onnx, LABELS)


@pytest.mark.parametrize('names', ["{0: 'car'}", repr({0: CLASS, 1: 'car'}), '{}'])
def test_a_graph_with_other_classes_than_labels_txt_is_refused(tmp_path: Path, names: str) -> None:
    onnx = _write_onnx(tmp_path / 'a.onnx', out_dims=['batch', 300, 6], names=names)
    with pytest.raises(ValueError, match='classes'):
        exp.check_onnx(onnx, LABELS)


def test_main_fetches_from_a_local_folder_checks_and_stops_before_tensorrt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assets = tmp_path / 'assets'
    assets.mkdir()
    onnx = _write_onnx(assets / exp.ONNX_FILE, out_dims=['batch', 300, 6], names=NAMES)
    monkeypatch.setattr(exp, 'ONNX_SHA256', hashlib.sha256(onnx.read_bytes()).hexdigest())
    monkeypatch.setattr(exp, 'WORK_DIR', tmp_path / 'work')
    assert exp.main(['--skip-tensorrt', '--asset-source', str(assets)]) == 0
    assert (tmp_path / 'work' / exp.ONNX_FILE).is_file()


def test_main_refuses_an_asset_that_is_not_the_pinned_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assets = tmp_path / 'assets'
    assets.mkdir()
    _write_onnx(assets / exp.ONNX_FILE, out_dims=['batch', 300, 6], names=NAMES)
    monkeypatch.setattr(exp, 'WORK_DIR', tmp_path / 'work')
    assert exp.main(['--skip-tensorrt', '--asset-source', str(assets)]) == 1
    assert 'pinned' in capsys.readouterr().err


def test_main_with_no_asset_source_is_unavailable_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exit 3 and the marker the installer reads: the group is reported unavailable, the install goes on."""
    empty = tmp_path / 'assets'
    empty.mkdir()
    monkeypatch.setattr(exp, 'WORK_DIR', tmp_path / 'work')
    assert exp.main(['--skip-tensorrt', '--asset-source', str(empty)]) == exp.EXIT_UNAVAILABLE == 3
    err = capsys.readouterr().err
    assert 'ONNX assets unavailable' in err
    assert 'OP_ONNX_ASSET_SOURCE' in err


def test_the_shipped_batch_is_the_trainers_onnx_export_batch() -> None:
    from src.services.training.yolo_triton_config import DEFAULT_MAX_BATCH

    assert exp.MAX_BATCH == DEFAULT_MAX_BATCH
    config = (ROOT / 'models' / 'identity_text_detector' / 'config.pbtxt').read_text()
    assert f'max_batch_size: {DEFAULT_MAX_BATCH}\n' in config
