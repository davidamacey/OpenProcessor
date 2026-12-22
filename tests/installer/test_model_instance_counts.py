"""One frame engine instance for the plate pair, the PaddleOCR pair and the MobileCLIP text tower.

A TensorRT plan holds activation memory for its profile's largest batch once per instance, and a
second instance of these models measured no gain (docs/design/v080_rust/02_sources.md, finding F1).
The shipped ``config.pbtxt`` says one; the installer's profile pass (``generate_all_configs``, run
by every install and upgrade after the seed sync) must not raise it again, because
``export/sync_model_seed.py`` carries an installed instance count across a refreshed config.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from installer_harness import REPO_ROOT, run_bash


if TYPE_CHECKING:
    from pathlib import Path

ONE_INSTANCE = (
    'plate_detector',
    'plate_reader',
    'paddleocr_det_trt_uint8',
    'paddleocr_rec_trt_uint8',
    'mobileclip2_s2_text_encoder',
)
#: Detectors and encoders whose instance count the profile still sets (two on the standard profile).
PROFILE_SIZED = ('yolov11_small_trt_end2end', 'mobileclip2_s2_image_encoder')

CONFIG = """name: "{name}"
platform: "tensorrt_plan"
max_batch_size: 8
dynamic_batching {{
  preferred_batch_size: [ 8 ]
}}
instance_group [
  {{
    count: {count}
    kind: KIND_GPU
    gpus: [0]
  }}
]
"""


def _counts(text: str) -> list[int]:
    return [int(c) for c in re.findall(r'^\s*count:\s*(\d+)', text, re.MULTILINE)]


@pytest.mark.parametrize('model', ONE_INSTANCE)
def test_the_shipped_config_runs_one_instance(model: str) -> None:
    text = (REPO_ROOT / 'models' / model / 'config.pbtxt').read_text()
    assert _counts(text) == [1], model


@pytest.mark.parametrize('model', PROFILE_SIZED)
def test_the_detector_and_the_image_encoder_keep_their_own_count(model: str) -> None:
    """The previous default detector and the MobileCLIP image encoder run one instance each: the engine holds
    every instance of the start list on the card, and a detector outside it loads on first use."""
    text = (REPO_ROOT / 'models' / model / 'config.pbtxt').read_text()
    assert _counts(text) == [1]


def _model_dir(tmp_path: Path, model: str, count: int) -> Path:
    directory = tmp_path / model
    directory.mkdir()
    (directory / 'config.pbtxt').write_text(CONFIG.format(name=model, count=count))
    return directory / 'config.pbtxt'


@pytest.mark.parametrize('profile', ['micro', 'small', 'standard', 'full'])
@pytest.mark.parametrize('model', ONE_INSTANCE)
def test_the_profile_pass_brings_an_installed_count_of_two_down_to_one(
    tmp_path: Path, bash, model: str, profile: str
) -> None:
    """An upgrade refreshes the config and carries the installed count (2 on an old install); the profile
    pass that runs right after (``generate_model_config``, as ``generate_all_configs`` calls it) is what
    brings it to one, on the plate pair as well as the models it always handled."""
    cfg = _model_dir(tmp_path, model, 2)
    result = bash(
        'set -euo pipefail; source scripts/lib/config.sh; '
        f'MODELS_DIR="{tmp_path}"; generate_model_config {model} {profile} 0'
    )
    assert result.returncode == 0, result.stderr
    assert _counts(cfg.read_text()) == [1]


def test_every_model_with_a_cap_is_in_the_profile_pass() -> None:
    """A model the pass never visits would keep whatever count the seed sync carried."""
    source = (REPO_ROOT / 'scripts' / 'lib' / 'config.sh').read_text()
    listed = re.search(r'generate_all_configs\(\) \{.*?local models=\((.*?)\)', source, re.DOTALL)
    assert listed
    visited = set(re.findall(r'"([a-z0-9_]+)"', listed.group(1)))
    assert set(ONE_INSTANCE) <= visited, sorted(set(ONE_INSTANCE) - visited)


@pytest.mark.parametrize(
    ('profile', 'expected'), [('micro', 1), ('small', 1), ('standard', 2), ('full', 4)]
)
def test_a_model_without_a_cap_still_follows_the_profile(
    tmp_path: Path, bash, profile: str, expected: int
) -> None:
    cfg = _model_dir(tmp_path, 'yolov11_small_trt_end2end', 1)
    result = bash(
        f'set -euo pipefail; source scripts/lib/config.sh; load_profile {profile}; '
        f'update_config_profile_settings "{cfg}" {profile} 0'
    )
    assert result.returncode == 0, result.stderr
    assert _counts(cfg.read_text()) == [expected]


@pytest.mark.parametrize(
    'writer', ['update_config_profile_settings', 'update_config_instance_settings']
)
def test_a_rewritten_model_config_keeps_its_mode(tmp_path: Path, writer: str) -> None:
    """The frame engine runs as another user: a config rewritten to 0600 (a bare `mktemp`) is one it cannot read."""
    cfg = tmp_path / 'config.pbtxt'
    cfg.write_text('max_batch_size: 1\ninstance_group [\n  { count: 1 gpus: [ 0 ] }\n]\n')
    cfg.chmod(0o644)
    done = run_bash(
        f'set -euo pipefail; source scripts/lib/config.sh; load_profile small; '
        f'{writer} "{cfg}" small 1'
    )
    assert done.returncode == 0, done.stderr
    assert cfg.stat().st_mode & 0o777 == 0o644
    assert 'gpus: [ 1 ]' in cfg.read_text()
    assert list(tmp_path.iterdir()) == [cfg]
