"""The bed's compose overlay: equal models, loopback engine ports, one read-only dataset mount."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from scripts.research.bench3 import overlay


DATASETS = Path('/data/artifacts_local/datasets')
MODELS = ['yolov11_small_trt_end2end', 'scrfd_10g_bnkps_uint8', 'arcface_w600k_r50_uint8']
TAG = 'baseline-python-before-rust'


def _load(stack: str, base: int = 6700) -> dict[str, dict]:
    text = overlay.render(stack, base_port=base, models=MODELS, datasets_dir=DATASETS)
    return yaml.safe_load(text)['services']


def test_stack_a_loads_only_the_models_of_the_plan() -> None:
    command = _load('a')['triton-server']['command']
    loads = [w for w in command if w.startswith('--load-model=')]
    assert loads == [f'--load-model={m}' for m in MODELS]
    assert '--model-control-mode=explicit' in command
    assert command[0] == 'tritonserver'


def _tag_triton_command() -> list[str] | None:
    done = subprocess.run(
        ['git', 'show', f'{TAG}:docker-compose.yml'], capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        return None
    return [str(w) for w in yaml.safe_load(done.stdout)['services']['triton-server']['command']]


@pytest.mark.skipif(_tag_triton_command() is None, reason=f'tag {TAG} is not in this clone')
def test_stack_a_flags_equal_the_tags_own_apart_from_the_loads() -> None:
    tag = [w for w in _tag_triton_command() or [] if not w.startswith('--load-model=')]
    ours = [w for w in _load('a')['triton-server']['command'] if not w.startswith('--load-model=')]
    assert ours == tag


@pytest.mark.skipif(_tag_triton_command() is None, reason=f'tag {TAG} is not in this clone')
def test_the_tag_really_hard_codes_more_models_than_the_plan() -> None:
    loads = [w for w in _tag_triton_command() or [] if w.startswith('--load-model=')]
    assert len(loads) > len(MODELS)


@pytest.mark.parametrize('stack', ['a', 'b', 'c'])
def test_the_frame_engine_grpc_is_published_on_loopback_at_base_plus_five(stack: str) -> None:
    ports = _load(stack, 6800)['frame-engine']['ports']
    assert ports == ['127.0.0.1:6805:8001']


def test_only_b_publishes_the_video_engine_grpc() -> None:
    assert _load('b', 6800)['video-engine-0']['ports'] == ['127.0.0.1:6806:50051']
    assert 'video-engine-0' not in _load('c')
    assert 'video-engine-0' not in _load('a')


@pytest.mark.parametrize('stack', ['a', 'b', 'c'])
def test_every_reader_mounts_the_datasets_read_only_at_one_path(stack: str) -> None:
    services = _load(stack)
    for name in overlay.READERS[stack]:
        assert f'{DATASETS}:/bench-data:ro' in services[name]['volumes']


def test_a_relative_datasets_folder_is_refused() -> None:
    with pytest.raises(ValueError, match='absolute'):
        overlay.render('a', base_port=6700, models=MODELS, datasets_dir=Path('datasets'))


@pytest.mark.parametrize('bad', [[], [''], ['a b'], ['a=b']])
def test_a_bad_model_list_is_refused(bad: list[str]) -> None:
    with pytest.raises(ValueError, match='model list'):
        overlay.triton_a_command(bad)


def test_unknown_stack_is_refused() -> None:
    with pytest.raises(ValueError, match='unknown stack'):
        overlay.render('d', base_port=1, models=MODELS, datasets_dir=DATASETS)


def test_main_writes_the_file(tmp_path: Path) -> None:
    out = tmp_path / 'sub' / 'o.yml'
    code = overlay.main(
        [
            '--stack', 'c', '--base-port', '6900', '--models', ','.join(MODELS),
            '--datasets-dir', str(DATASETS), '--out', str(out),
        ]
    )  # fmt: skip
    assert code == 0
    assert yaml.safe_load(out.read_text())['services']['frame-engine']['ports']
