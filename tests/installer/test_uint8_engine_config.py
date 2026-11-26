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
