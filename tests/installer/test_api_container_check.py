"""Containers are found through compose, not by a bare name match.

The container is named ``${COMPOSE_PROJECT_NAME}-api``, so ``docker ps | grep
'^api$'`` never matched and the download command always took the
temporary-container branch (#187). Everything runs against the docker shim.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from installer_harness import run_bash


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

PROJECT = 'opcheck'
CLI_CORE = 'scripts/lib/cli_core.sh'
INSTALL = '/app/export/install_weights.py --sources-only'


def _running_api(shimmed: Shimmed) -> None:
    shimmed.containers([(PROJECT, '/srv/op', f'{PROJECT}-api', '')])
    shimmed.flag('api_container')
    shimmed.flag('allow_mutations')


def _compose_calls(shimmed: Shimmed) -> list[str]:
    return shimmed.log_lines('docker compose')


def _download(shimmed: Shimmed, repo_root: Path, tmp_path: Path, target: str) -> list[str]:
    _running_api(shimmed)
    script = f"""
set -u
PROJECT_DIR={tmp_path}
source {repo_root}/scripts/lib/colors.sh
source {repo_root}/{CLI_CORE}
dc() {{ docker compose -p {PROJECT} "$@"; }}
cmd_download {target}
"""
    result = run_bash(script, env=shimmed.env())
    assert result.returncode == 0, result.stdout + result.stderr
    calls = _compose_calls(shimmed)
    assert not any(' exec ' in c for c in calls), calls
    return calls


def test_download_ocr_always_runs_in_a_temporary_export_container(
    shimmed: Shimmed, repo_root: Path, tmp_path: Path
) -> None:
    """The API image has no export/ and no toolchain; a running api is never the place."""
    calls = _download(shimmed, repo_root, tmp_path, 'ocr')
    assert any(
        f'-p {PROJECT} run --rm --no-deps -T model-export python {INSTALL}' in c
        and 'paddleocr_det_trt_uint8 paddleocr_rec_trt_uint8' in c
        for c in calls
    ), calls


def test_download_all_and_essential_name_what_they_fetch(
    shimmed: Shimmed, repo_root: Path, tmp_path: Path
) -> None:
    every = _download(shimmed, repo_root, tmp_path, 'all')
    assert any(f'python {INSTALL}' in c and ' --all' in c for c in every), every
    essential = _download(shimmed, repo_root, tmp_path, 'essential')
    assert any(
        f'python {INSTALL}' in c
        and 'yolov11_small_trt_end2end scrfd_10g_bnkps arcface_w600k_r50' in c
        for c in essential
    ), essential


def test_download_of_one_model_passes_its_name(
    shimmed: Shimmed, repo_root: Path, tmp_path: Path
) -> None:
    calls = _download(shimmed, repo_root, tmp_path, 'pe_text_encoder')
    assert any(
        f'python {INSTALL}' in c and c.rstrip().endswith('pe_text_encoder') for c in calls
    ), calls
