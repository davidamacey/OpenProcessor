"""A uint8 engine's config keeps the max batch the exporter built it with."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest


if TYPE_CHECKING:
    from pathlib import Path


CONFIG = """name: "{name}"
platform: "tensorrt_plan"
max_batch_size: {batch}
dynamic_batching {{
  preferred_batch_size: [ 1 ]
}}
instance_group [
  {{
    count: 1
    kind: KIND_GPU
    gpus: [ 0 ]
  }}
]
"""


@pytest.mark.parametrize(
    ('name', 'batch'),
    [('paddleocr_det_trt_uint8', 1), ('paddleocr_rec_trt_uint8', 16)],
)
def test_generate_uint8_engine_config_keeps_engine_max_batch(
    tmp_path: Path, bash, name: str, batch: int
) -> None:
    cfg = tmp_path / 'config.pbtxt'
    cfg.write_text(CONFIG.format(name=name, batch=batch))
    result = bash(
        'set -euo pipefail; source scripts/lib/config.sh; load_profile standard; '
        f'generate_uint8_engine_config "{cfg}" standard 2'
    )
    assert result.returncode == 0, result.stderr
    text = cfg.read_text()
    assert f'max_batch_size: {batch}\n' in text
    assert 'preferred_batch_size: [ 1 ]' in text
    assert 'gpus: [ 2 ]' in text


def _heal(tmp_path: Path, bash, name: str, config_batch: int, backup_batch: int | None):
    model = tmp_path / name
    model.mkdir()
    (model / 'config.pbtxt').write_text(
        CONFIG.format(name=name, batch=config_batch).replace('gpus: [ 0 ]', 'gpus: [ 2 ]')
    )
    if backup_batch is not None:
        (model / 'config.pbtxt.backup').write_text(CONFIG.format(name=name, batch=backup_batch))
    result = bash(
        'set -euo pipefail; source scripts/lib/colors.sh; source scripts/lib/uint8_config_heal.sh; '
        f'heal_uint8_engine_configs "{tmp_path}"'
    )
    assert result.returncode == 0, result.stderr
    return (model / 'config.pbtxt').read_text()


def test_heal_restores_built_max_batch_and_keeps_tuning(tmp_path: Path, bash) -> None:
    text = _heal(tmp_path, bash, 'paddleocr_det_trt_uint8', 16, 1)
    assert 'max_batch_size: 1\n' in text
    assert 'gpus: [ 2 ]' in text


@pytest.mark.parametrize(
    ('name', 'config', 'backup'),
    [
        ('paddleocr_det_trt_uint8', 1, 1),
        ('paddleocr_rec_trt_uint8', 16, 16),
        ('paddleocr_det_trt_uint8', 16, None),
    ],
)
def test_heal_leaves_a_matching_or_unbacked_config(
    tmp_path: Path, bash, name: str, config: int, backup
) -> None:
    text = _heal(tmp_path, bash, name, config, backup)
    assert f'max_batch_size: {config}\n' in text
