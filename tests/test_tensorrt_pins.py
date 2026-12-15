"""One TensorRT version everywhere: the frame-engine image's libs wheel, the export image's
builder wheel and the headers the `gpu_trt` shim is built against (plan 09 section 7.2)."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRAME_ENGINE = ROOT / 'docker' / 'frame-engine'
HEADER = ROOT / 'engine' / 'crates' / 'gpu_trt' / 'include' / 'NvInferVersion.h'


def _pin(path: Path, name: str) -> str:
    (version,) = re.findall(rf'^{re.escape(name)}==(\S+)', path.read_text(encoding='utf-8'), re.M)
    return version


def _header_version() -> str:
    text = HEADER.read_text(encoding='utf-8')
    parts = [
        re.search(rf'#define TRT_{p}_ENTERPRISE (\d+)', text)
        for p in ('MAJOR', 'MINOR', 'PATCH', 'BUILD')
    ]
    assert all(parts), HEADER
    return '.'.join(m.group(1) for m in parts if m)


def test_frame_engine_export_and_header_name_one_tensorrt_version() -> None:
    libs = _pin(FRAME_ENGINE / 'cuda-pins.txt', 'tensorrt-cu13-libs')
    builder = _pin(ROOT / 'requirements' / 'requirements-export.txt', 'tensorrt-cu13')
    assert libs == builder == _header_version() == '11.5.0.63'


def test_the_libs_wheel_is_pinned_by_sha256() -> None:
    text = (FRAME_ENGINE / 'cuda-pins.txt').read_text(encoding='utf-8')
    assert re.search(r'^tensorrt-cu13-libs==11\.5\.0\.63 --hash=sha256:[0-9a-f]{64}$', text, re.M)


def test_the_bill_of_materials_lists_the_wheel_at_the_pinned_version() -> None:
    bom = json.loads((FRAME_ENGINE / 'vendored-c-libraries.cdx.json').read_text(encoding='utf-8'))
    purls = {c['purl'] for c in bom['components']}
    assert f'pkg:pypi/tensorrt-cu13-libs@{_header_version()}' in purls


def test_the_export_stage_reads_nvidias_index_for_the_builder_pin() -> None:
    dockerfile = (ROOT / 'Dockerfile').read_text(encoding='utf-8')
    stage = dockerfile.split('AS builder-export', 1)[1].split('\nFROM ', 1)[0]
    assert '--extra-index-url https://pypi.nvidia.com' in stage
    assert '-r requirements-export.txt' in stage


def test_the_image_copies_both_libraries_and_labels_the_licence() -> None:
    text = (FRAME_ENGINE / 'Dockerfile').read_text(encoding='utf-8')
    for needle in (
        'libnvinfer.so.11',
        'libnvinfer_plugin.so.11',
        'LicenseRef-NVIDIA-TensorRT-SLA',
        'LICENSING.txt',
    ):
        assert needle in text, needle
