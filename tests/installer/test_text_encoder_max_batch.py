"""The MobileCLIP text tower keeps its committed max batch: a GPU profile sizes the instance count and
the GPU, never the batch, so the arena stays at the size the model was committed with."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path


def test_the_profile_pass_keeps_the_committed_max_batch_of_the_mobileclip_text_tower(
    tmp_path: Path, bash
) -> None:
    model = 'mobileclip2_s2_text_encoder'
    committed = (REPO_ROOT / 'models' / model / 'config.pbtxt').read_text()
    (tmp_path / model).mkdir()
    cfg = tmp_path / model / 'config.pbtxt'
    cfg.write_text(committed)

    result = bash(
        'set -euo pipefail; source scripts/lib/config.sh; '
        f'MODELS_DIR="{tmp_path}"; generate_model_config {model} standard 0'
    )

    assert result.returncode == 0, result.stderr
    assert re.search(r'^max_batch_size:\s*(\d+)$', cfg.read_text(), re.MULTILINE).group(1) == (  # type: ignore[union-attr]
        re.search(r'^max_batch_size:\s*(\d+)$', committed, re.MULTILINE).group(1)  # type: ignore[union-attr]
    )


def test_a_fresh_fp32_arcface_config_takes_the_memory_sized_max_batch(tmp_path: Path, bash) -> None:
    """The profile pass writes a missing FP32 ArcFace config at max batch 32, not 128: the arena is linear
    in the max batch, and the recogniser embeds at most one call's worth of faces at a time."""
    (tmp_path / 'arcface_w600k_r50').mkdir()
    result = bash(
        'set -euo pipefail; source scripts/lib/config.sh; '
        f'MODELS_DIR="{tmp_path}"; generate_model_config arcface_w600k_r50 standard 0'
    )

    assert result.returncode == 0, result.stderr
    text = (tmp_path / 'arcface_w600k_r50' / 'config.pbtxt').read_text()
    assert re.search(r'^max_batch_size:\s*(\d+)$', text, re.MULTILINE).group(1) == '32'  # type: ignore[union-attr]
