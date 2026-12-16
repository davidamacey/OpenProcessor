"""`openprocessor vlm use` writes the model's settings the way the installer does (plan 25 card E4a): every name the
installer computes goes to ``.install/managed.env`` and a line of it in ``.env`` is dropped, because ``.env`` wins and
an old model's parser, chat template or extra arguments would otherwise outlive the switch. The backup a failed
switch restores holds both files."""

from __future__ import annotations

import shutil
import stat
import subprocess
from typing import TYPE_CHECKING

from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

LIB = REPO_ROOT / 'scripts' / 'lib'
STALE = (
    'VLM_REASONING_PARSER=old-parser\n'
    'VLM_CHAT_TEMPLATE=/old/template.jinja\n'
    'VLM_EXTRA_ARGS=--old-arg\n'
    'VLM_MAX_MODEL_LEN=1000\n'
)


def _bash(proj: Path, script: str) -> subprocess.CompletedProcess:
    stubs = (
        'log_error() { echo "$*" >&2; }; log_warn() { echo "$*" >&2; }; log_info() { :; }\n'
        'vlm_catalog_field() { case "$2" in reasoning_parser) echo new-parser;; chat_template) echo;; '
        'extra_args) echo "--new-arg";; served_context) echo 32768;; max_images) echo 4;; revision) echo rev1;; '
        'vram_gb) echo 24;; esac; }\n'
        'vlm_gpu_memory_utilization() { echo 0.80; }\n'
    )
    return subprocess.run(
        [
            'bash',
            '-c',
            f'PROJECT_DIR="{proj}"\n{stubs}source "{LIB}/vlm_switch.sh"\n{script}',
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env={'PATH': '/usr/bin:/bin'},
    )


def _proj(tmp_path: Path) -> Path:
    proj = tmp_path / 'proj'
    (proj / '.install').mkdir(parents=True)
    shutil.copy(REPO_ROOT / 'env.template', proj / 'env.template')
    (proj / '.env').write_text('COMPOSE_PROJECT_NAME=photos\n' + STALE)
    (proj / '.install' / 'managed.env').write_text('GPU_PROFILE=full\n')
    return proj


def test_the_model_settings_go_to_managed_env_and_leave_no_stale_line_in_env(
    tmp_path: Path,
) -> None:
    proj = _proj(tmp_path)
    done = _bash(proj, '_vlm_write_env catalog-id org/model img:tag 0 24576 0')
    assert done.returncode == 0, done.stderr
    env = (proj / '.env').read_text()
    managed = (proj / '.install' / 'managed.env').read_text().splitlines()
    assert env == 'COMPOSE_PROJECT_NAME=photos\n'
    for line in (
        'VLM_CATALOG_ID=catalog-id',
        'VLM_REASONING_PARSER=new-parser',
        'VLM_CHAT_TEMPLATE=',
        'VLM_EXTRA_ARGS=--new-arg',
        'VLM_MAX_MODEL_LEN=32768',
        'GPU_PROFILE=full',
    ):
        assert line in managed


def test_the_backup_of_a_switch_holds_both_files_and_the_restore_puts_both_back(
    tmp_path: Path,
) -> None:
    proj = _proj(tmp_path)
    done = _bash(
        proj,
        'b="$(_vlm_env_backup)" || exit 1\n'
        '_vlm_write_env catalog-id org/model img:tag 0 24576 0 || exit 2\n'
        '_vlm_env_restore "$b" || exit 3\n'
        '[[ ! -e "$b" && ! -e "$b.managed" ]] || exit 4',
    )
    assert done.returncode == 0, (done.returncode, done.stderr)
    assert (proj / '.env').read_text() == 'COMPOSE_PROJECT_NAME=photos\n' + STALE
    assert (proj / '.install' / 'managed.env').read_text() == 'GPU_PROFILE=full\n'
    assert stat.S_IMODE((proj / '.install' / 'managed.env').stat().st_mode) == 0o600
