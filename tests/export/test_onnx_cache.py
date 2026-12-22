"""A second install against a full ``--model-cache`` rewrites none of the ONNX files in it.

Gate evidence (chapter 7, s3 install row): 16 of 47 cached files had the same size and a new
mtime after the second install, because every build script wrote its ONNX intermediates again.
The writers now go through ``export/onnx_cache.py``: a file is reused while its stamp holds the key
of what would be built now. Tiny stand-in graphs, no GPU, no TensorRT, no downloaded weights.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


EXPORT_DIR = Path(__file__).resolve().parents[2] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

import onnx_cache


def _age(path: Path) -> int:
    """Move the file's mtime into the past so a rewrite is visible whatever the clock resolution."""
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    return path.stat().st_mtime_ns


def test_a_current_file_is_not_built_again(tmp_path: Path) -> None:
    source = tmp_path / 'weights.pt'
    source.write_bytes(b'weights')
    out = tmp_path / 'm.onnx'
    calls: list[int] = []

    def build() -> None:
        calls.append(1)
        out.write_bytes(b'onnx bytes')

    onnx_cache.reuse_or_build(out, build, inputs=[source], params='p')
    before = _age(out)
    onnx_cache.reuse_or_build(out, build, inputs=[source], params='p')

    assert calls == [1]
    assert out.stat().st_mtime_ns == before


@pytest.mark.parametrize(
    'change', ['input', 'params', 'recipe', 'size', 'content', 'stamp', 'output']
)
def test_a_file_that_is_not_current_is_built_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    source = tmp_path / 'weights.pt'
    source.write_bytes(b'weights')
    out = tmp_path / 'm.onnx'
    calls: list[int] = []

    def build() -> None:
        calls.append(1)
        out.write_bytes(b'onnx bytes')

    onnx_cache.reuse_or_build(out, build, inputs=[source], params='p')
    params = 'p'
    if change == 'input':
        source.write_bytes(b'other weights')
    elif change == 'params':
        params = 'q'
    elif change == 'recipe':
        monkeypatch.setattr(onnx_cache, '_recipe_digest', lambda: 'another recipe')
    elif change == 'size':
        out.write_bytes(b'cut')
    elif change == 'content':
        out.write_bytes(b'ONNX BYTES')
    elif change == 'stamp':
        onnx_cache.stamp_path(out).write_text('not json')
    else:
        out.unlink()

    onnx_cache.reuse_or_build(out, build, inputs=[source], params=params)

    assert calls == [1, 1]


def test_an_interrupted_build_leaves_no_stamp(tmp_path: Path) -> None:
    out = tmp_path / 'm.onnx'
    onnx_cache.reuse_or_build(out, lambda: out.write_bytes(b'good'), params='p')

    def broken() -> None:
        out.write_bytes(b'go')
        raise RuntimeError('killed')

    with pytest.raises(RuntimeError, match='killed'):
        onnx_cache.reuse_or_build(out, broken, params='other')

    assert not onnx_cache.stamp_path(out).exists()
    calls: list[int] = []

    def rebuild() -> None:
        calls.append(1)
        out.write_bytes(b'good again')

    onnx_cache.reuse_or_build(out, rebuild, params='other')
    assert calls == [1]
