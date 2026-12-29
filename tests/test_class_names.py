"""Tests for src/utils/class_names.py.

a promoted model's
detections used to always come back labeled from the stock 80-class COCO
vocabulary regardless of which model actually produced the class ids
(src/utils/affine.py:344's bare ``COCO_CLASSES.get(...)``). These tests
cover the resolver in isolation, against a fake model repo -- no frame engine,
no GPU.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from src.utils import class_names as cn


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _clear_cache_and_env(monkeypatch: pytest.MonkeyPatch):
    """Every test gets a clean class-name cache and no OP_MODEL_REPO
    leaking in from the real environment."""
    cn.clear_class_name_cache()
    monkeypatch.delenv('OP_MODEL_REPO', raising=False)
    yield
    cn.clear_class_name_cache()


def _point_at(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))
    return tmp_path


class TestLabelsFileResolution:
    def test_reads_the_models_own_labels_txt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        models_dir = _point_at(tmp_path, monkeypatch)
        model_dir = models_dir / 'vehicle_detector_v1'
        model_dir.mkdir()
        (model_dir / 'labels.txt').write_text('car\ntruck\nbus\n')

        names = cn.get_class_names('vehicle_detector_v1')

        assert names == {0: 'car', 1: 'truck', 2: 'bus'}
        assert cn.resolve_class_name('vehicle_detector_v1', 0) == 'car'
        assert cn.resolve_class_name('vehicle_detector_v1', 2) == 'bus'

    def test_a_promoted_models_class_0_is_never_read_as_coco_person(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The symptom: a vehicle detector's class 0 ('car')
        must not come back as COCO's class 0 ('person'), or any other
        COCO word that happens to share the id."""
        models_dir = _point_at(tmp_path, monkeypatch)
        model_dir = models_dir / 'vehicle_detector_v1'
        model_dir.mkdir()
        (model_dir / 'labels.txt').write_text('car\ntruck\nbus\n')

        assert cn.resolve_class_name('vehicle_detector_v1', 0) == 'car'
        assert cn.resolve_class_name('vehicle_detector_v1', 0) != 'person'

    def test_an_id_the_labels_give_no_name_is_refused_not_named_by_its_number(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        models_dir = _point_at(tmp_path, monkeypatch)
        model_dir = models_dir / 'vehicle_detector_v1'
        model_dir.mkdir()
        (model_dir / 'labels.txt').write_text('car\n')

        with pytest.raises(ValueError, match='vehicle_detector_v1 has no name for class 7'):
            cn.resolve_class_name('vehicle_detector_v1', 7)

    def test_blank_lines_in_labels_txt_are_gaps_not_names(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        models_dir = _point_at(tmp_path, monkeypatch)
        model_dir = models_dir / 'gappy_v1'
        model_dir.mkdir()
        (model_dir / 'labels.txt').write_text('car\n\nbus\n')

        names = cn.get_class_names('gappy_v1')

        assert names == {0: 'car', 2: 'bus'}
        with pytest.raises(ValueError, match='class 1'):
            cn.resolve_class_name('gappy_v1', 1)


class TestConfigLabelFilenameFallback:
    def test_falls_back_to_a_label_filename_referenced_in_config_pbtxt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        models_dir = _point_at(tmp_path, monkeypatch)
        model_dir = models_dir / 'third_party_model'
        model_dir.mkdir()
        (model_dir / 'config.pbtxt').write_text(
            'name: "third_party_model"\n'
            'output [\n'
            '  { name: "output0" label_filename: "my_labels.txt" }\n'
            ']\n'
        )
        (model_dir / 'my_labels.txt').write_text('cat\ndog\n')

        names = cn.get_class_names('third_party_model')

        assert names == {0: 'cat', 1: 'dog'}

    def test_missing_referenced_label_filename_does_not_crash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        models_dir = _point_at(tmp_path, monkeypatch)
        model_dir = models_dir / 'third_party_model'
        model_dir.mkdir()
        (model_dir / 'config.pbtxt').write_text(
            'output [ { label_filename: "does_not_exist.txt" } ]\n'
        )

        assert cn.get_class_names('third_party_model') == {}
        with pytest.raises(ValueError, match='class 0'):
            cn.resolve_class_name('third_party_model', 0)


class TestStockCocoFallback:
    def test_stock_detector_with_missing_labels_txt_names_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No COCO special case remains (class identity invariant): even
        the stock detector name has no names if its labels.txt is ever
        absent, exactly like any other model."""
        _point_at(tmp_path, monkeypatch)

        names = cn.get_class_names('yolov11_small_trt_end2end')

        assert names == {}
        with pytest.raises(ValueError, match='class 0'):
            cn.resolve_class_name('yolov11_small_trt_end2end', 0)

    def test_an_unrecognized_model_with_no_labels_never_gets_coco_names(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The bug: a promoted model with no labels.txt (not
        yet written, or removed) has no names,
        and never silently borrows COCO's vocabulary."""
        _point_at(tmp_path, monkeypatch)

        names = cn.get_class_names('some_promoted_model_v3')

        assert names == {}
        with pytest.raises(ValueError, match='class 0'):
            cn.resolve_class_name('some_promoted_model_v3', 0)


class TestCaching:
    def test_rewritten_labels_file_is_seen_without_any_invalidation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Another worker process promotes: this process never gets a call,
        only the file changes."""
        models_dir = _point_at(tmp_path, monkeypatch)
        model_dir = models_dir / 'cached_v1'
        model_dir.mkdir()
        labels = model_dir / 'labels.txt'
        labels.write_text('car\n')
        before = labels.stat().st_mtime_ns
        assert cn.get_class_names('cached_v1') == {0: 'car'}

        labels.write_text('car\n')
        labels.write_text('truck\n')
        os.utime(labels, ns=(before + 1_000_000, before + 1_000_000))

        assert cn.get_class_names('cached_v1') == {0: 'truck'}

    def test_same_size_rewrite_with_new_mtime_is_seen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        models_dir = _point_at(tmp_path, monkeypatch)
        model_dir = models_dir / 'cached_v1'
        model_dir.mkdir()
        labels = model_dir / 'labels.txt'
        labels.write_text('car\n')
        before = labels.stat().st_mtime_ns
        cn.get_class_names('cached_v1')

        labels.write_text('bus\n')
        os.utime(labels, ns=(before + 5_000_000, before + 5_000_000))

        assert cn.get_class_names('cached_v1') == {0: 'bus'}

    def test_unchanged_file_is_not_re_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        models_dir = _point_at(tmp_path, monkeypatch)
        model_dir = models_dir / 'cached_v1'
        model_dir.mkdir()
        (model_dir / 'labels.txt').write_text('car\n')
        real = cn._read_labels_file
        calls: list[Path] = []

        def counting(path: Path):
            calls.append(path)
            return real(path)

        monkeypatch.setattr(cn, '_read_labels_file', counting)
        cn.get_class_names('cached_v1')
        cn.get_class_names('cached_v1')

        assert len(calls) == 1

    def test_missing_labels_file_is_not_cached(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        models_dir = _point_at(tmp_path, monkeypatch)
        model_dir = models_dir / 'late_v1'
        model_dir.mkdir()
        assert cn.get_class_names('late_v1') == {}

        (model_dir / 'labels.txt').write_text('car\n')

        assert cn.get_class_names('late_v1') == {0: 'car'}
