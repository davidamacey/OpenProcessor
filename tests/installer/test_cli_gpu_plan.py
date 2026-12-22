"""``openprocessor gpu plan`` explains and checks the PE encoder placement, driven through the
installer shim harness (nvidia-smi and docker are test doubles)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import test_cli_project
from test_cli_project import cli
from test_cli_vlm import set_env


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

inst = test_cli_project.inst

TWO_A6000 = '0, NVIDIA RTX A6000, 49140, 100, 8.6\n2, NVIDIA RTX A6000, 49140, 100, 8.6\n'


def test_gpu_plan_lists_every_pe_card_and_the_primary(shimmed: Shimmed, inst: Path) -> None:
    shimmed.gpus(TWO_A6000)
    set_env(inst, FRAME_ENGINE_GPU_ID='0,2')
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert done.returncode == 0, done.stderr
    assert 'GPU 0 role=primary' in done.stdout
    assert 'GPU 2 role=pe' in done.stdout


def test_gpu_plan_refuses_a_gpu_the_host_does_not_have(shimmed: Shimmed, inst: Path) -> None:
    shimmed.gpus(TWO_A6000)
    set_env(inst, FRAME_ENGINE_GPU_ID='0,1')
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert done.returncode == 1
    assert 'GPU 1 is not present' in done.stdout + done.stderr


def test_gpu_plan_refuses_mixed_compute_capability(shimmed: Shimmed, inst: Path) -> None:
    shimmed.gpus('0, NVIDIA RTX A6000, 49140, 100, 8.6\n1, NVIDIA RTX 4090, 24564, 100, 8.9\n')
    set_env(inst, FRAME_ENGINE_GPU_ID='0,1')
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert done.returncode == 1
    assert 'compute capabilities' in done.stdout + done.stderr


def test_gpu_plan_budgets_both_encoders_on_every_pe_card(shimmed: Shimmed, inst: Path) -> None:
    """The frame engine runs an instance of the frame encoder and one of the crop encoder on every listed
    card, so a card is planned for both (each one's GPU_MIB_PER_INSTANCE)."""
    shimmed.gpus(TWO_A6000)
    set_env(inst, FRAME_ENGINE_GPU_ID='0,2')
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert done.returncode == 0, done.stderr
    assert 'PE encoders (frame + crop, about 2304 MiB per card)' in done.stdout


def test_gpu_plan_budgets_the_336_crop_encoder_at_its_own_figure(
    shimmed: Shimmed, inst: Path
) -> None:
    """The shipped config is the 224 build's (768 MiB); a deployment set to 336 is planned at
    least at 1024, never at the other size's reading."""
    shimmed.gpus(TWO_A6000)
    set_env(inst, FRAME_ENGINE_GPU_ID='0,2', PE_CROP_SIZE='336')
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert done.returncode == 0, done.stderr
    assert 'PE encoders (frame + crop, about 2560 MiB per card)' in done.stdout


PROJECT_KEYS = ('SEGMENTER_GPU_ID', 'VLM_GPU_ID', 'OP_TRAIN_GPU_ORDER')


def test_gpu_plan_of_a_library_only_install_places_no_project_service(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.gpus(TWO_A6000)
    set_env(inst, COMPOSE_PROFILES='cropwright,render', VLM_CATALOG_ID='qwen3-vl-4b')
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert done.returncode == 0, done.stderr
    for key in PROJECT_KEYS:
        assert f'{key}=' not in done.stdout, key
    assert 'VLM (' not in done.stdout
    assert 'FRAME_ENGINE_GPU_ID=' in done.stdout
    assert 'engine models (profile' in done.stdout


def test_gpu_plan_names_a_project_service_when_its_profile_is_on(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.gpus(TWO_A6000)
    set_env(
        inst,
        COMPOSE_PROFILES='curation,segmenter,vlm,training,cropwright',
        VLM_CATALOG_ID='qwen3-vl-4b',
        VLM_GPU_ID='0',
        OP_TRAIN_GPU_ORDER='2',
    )
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert done.returncode == 0, done.stderr
    for key in PROJECT_KEYS:
        assert f'{key}=' in done.stdout, key
    assert 'VLM (qwen3-vl-4b): about ' in done.stdout
    assert ' GB on GPU 0' in done.stdout


def test_gpu_plan_states_the_engine_models_planned_on_the_primary_card(
    shimmed: Shimmed, inst: Path
) -> None:
    shimmed.gpus(TWO_A6000)
    set_env(inst, FRAME_ENGINE_GPU_ID='2', GPU_PROFILE='full')
    done = cli(shimmed, inst, 'gpu', 'plan')
    assert done.returncode == 0, done.stderr
    assert 'engine models (profile full): about 17408 MiB on GPU 2' in done.stdout
