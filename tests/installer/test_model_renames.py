"""``migrate_model_renames`` (scripts/lib/model_renames.sh): the 0.8.0 upgrade carries the plate model files and
the preload names over to the new names. It copies, never moves or deletes, the supplied detector (the owner's own,
irreplaceable model); a rerun does nothing. No Docker: temp folders and bash only.
"""

from __future__ import annotations

import hashlib
import subprocess
from typing import TYPE_CHECKING

from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path


OLD_DET, NEW_DET = 'identity_text_detector', 'plate_detector'
OLD_RDR, NEW_RDR = 'identity_text_reader', 'plate_reader'


def _run(root: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    script = (
        f'source {REPO_ROOT}/scripts/lib/bind_dirs.sh; source {REPO_ROOT}/scripts/lib/model_renames.sh; '
        f'migrate_model_renames "$1" {" ".join(flags)}'
    )
    return subprocess.run(
        ['bash', '-c', script, 'x', str(root)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _supplied(root: Path, ext: str = 'pt', data: bytes = b'owner-detector') -> Path:
    path = root / 'cache' / 'pytorch_models' / OLD_DET / f'{OLD_DET}.{ext}'
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    return path


def _env(root: Path, preload: str) -> Path:
    env = root / '.env'
    env.write_text(f'OP_FOO=1\nOP_MODEL_PRELOAD={preload}\n# OP_MODEL_PRELOAD={OLD_DET}\n')
    return env


def test_the_supplied_detector_is_copied_with_the_same_hash_and_the_old_copy_stays(
    tmp_path: Path,
) -> None:
    old = _supplied(tmp_path)
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    new = tmp_path / 'cache' / 'pytorch_models' / NEW_DET / f'{NEW_DET}.pt'
    assert new.read_bytes() == b'owner-detector'
    assert _sha(new) == _sha(old)
    assert old.read_bytes() == b'owner-detector'
    assert str(old) in done.stderr


def test_an_onnx_export_is_copied_too(tmp_path: Path) -> None:
    _supplied(tmp_path, 'onnx', b'onnx-bytes')
    assert _run(tmp_path).returncode == 0
    assert (
        tmp_path / 'cache' / 'pytorch_models' / NEW_DET / f'{NEW_DET}.onnx'
    ).read_bytes() == b'onnx-bytes'


def test_a_different_file_at_the_new_path_is_refused_naming_both_and_nothing_is_touched(
    tmp_path: Path,
) -> None:
    old = _supplied(tmp_path)
    new = tmp_path / 'cache' / 'pytorch_models' / NEW_DET / f'{NEW_DET}.pt'
    new.parent.mkdir(parents=True)
    new.write_bytes(b'something-else')
    done = _run(tmp_path)
    assert done.returncode != 0
    assert str(old) in done.stderr
    assert str(new) in done.stderr
    assert new.read_bytes() == b'something-else'
    assert old.read_bytes() == b'owner-detector'


def test_the_same_file_at_the_new_path_is_left_alone(tmp_path: Path) -> None:
    _supplied(tmp_path)
    new = tmp_path / 'cache' / 'pytorch_models' / NEW_DET / f'{NEW_DET}.pt'
    new.parent.mkdir(parents=True)
    new.write_bytes(b'owner-detector')
    assert _run(tmp_path).returncode == 0
    assert new.read_bytes() == b'owner-detector'


def test_the_cache_folder_of_the_env_is_the_one_used(tmp_path: Path) -> None:
    cache = tmp_path / 'shared-cache'
    (tmp_path / '.env').write_text(f'OP_MODEL_CACHE_DIR={cache}\n')
    path = cache / 'pytorch_models' / OLD_DET / f'{OLD_DET}.pt'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'x')
    assert _run(tmp_path).returncode == 0
    assert (cache / 'pytorch_models' / NEW_DET / f'{NEW_DET}.pt').read_bytes() == b'x'


def test_a_converted_model_folder_moves_and_its_seed_files_go(tmp_path: Path) -> None:
    old = tmp_path / 'models' / OLD_DET
    (old / '1').mkdir(parents=True)
    (old / '1' / 'model.safetensors').write_bytes(b'w')
    for seed in ('config.pbtxt', 'labels.txt', 'MODEL_VERSION'):
        (old / seed).write_text('seed')
    assert _run(tmp_path).returncode == 0
    assert (tmp_path / 'models' / NEW_DET / '1' / 'model.safetensors').read_bytes() == b'w'
    assert not old.exists()


def test_a_file_the_installer_did_not_write_keeps_the_old_folder_and_is_reported(
    tmp_path: Path,
) -> None:
    old = tmp_path / 'models' / OLD_RDR
    (old / '1').mkdir(parents=True)
    (old / 'config.pbtxt').write_text('seed')
    (old / 'my-notes.txt').write_text('mine')
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / 'models' / NEW_RDR / '1').is_dir()
    assert (old / 'my-notes.txt').read_text() == 'mine'
    assert not (old / 'config.pbtxt').exists()
    assert 'my-notes.txt' in done.stderr


def test_both_version_folders_present_is_refused_naming_both(tmp_path: Path) -> None:
    for name in (OLD_DET, NEW_DET):
        (tmp_path / 'models' / name / '1').mkdir(parents=True)
    done = _run(tmp_path)
    assert done.returncode != 0
    assert str(tmp_path / 'models' / OLD_DET / '1') in done.stderr
    assert str(tmp_path / 'models' / NEW_DET / '1') in done.stderr


def test_the_preload_names_are_rewritten_as_whole_tokens_and_the_old_env_is_kept(
    tmp_path: Path,
) -> None:
    env = _env(tmp_path, f'yolo,{OLD_DET},{OLD_RDR},my_{OLD_DET}_copy,pe')
    before = env.read_text()
    assert _run(tmp_path).returncode == 0
    lines = env.read_text().splitlines()
    assert lines[1] == f'OP_MODEL_PRELOAD=yolo,{NEW_DET},{NEW_RDR},my_{OLD_DET}_copy,pe'
    assert lines[0] == 'OP_FOO=1'
    assert lines[2] == f'# OP_MODEL_PRELOAD={OLD_DET}'
    backup = tmp_path / '.env.pre-0.8.0'
    assert backup.read_text() == before
    assert oct(backup.stat().st_mode & 0o777) == '0o600'


def test_an_existing_backup_is_the_first_one_kept(tmp_path: Path) -> None:
    _env(tmp_path, OLD_DET)
    backup = tmp_path / '.env.pre-0.8.0'
    backup.write_text('first')
    assert _run(tmp_path).returncode == 0
    assert backup.read_text() == 'first'


def test_a_quoted_preload_keeps_its_quotes(tmp_path: Path) -> None:
    env = _env(tmp_path, f'"yolo,{OLD_RDR}"')
    assert _run(tmp_path).returncode == 0
    assert env.read_text().splitlines()[1] == f'OP_MODEL_PRELOAD="yolo,{NEW_RDR}"'


def test_a_dry_run_prints_every_action_and_changes_nothing(tmp_path: Path) -> None:
    _supplied(tmp_path)
    (tmp_path / 'models' / OLD_RDR / '1').mkdir(parents=True)
    env = _env(tmp_path, OLD_DET)
    before = env.read_text()
    done = _run(tmp_path, '--dry-run')
    assert done.returncode == 0, done.stderr
    assert 'DRY' in done.stderr
    assert not (tmp_path / 'cache' / 'pytorch_models' / NEW_DET).exists()
    assert (tmp_path / 'models' / OLD_RDR / '1').is_dir()
    assert env.read_text() == before
    assert not (tmp_path / '.env.pre-0.8.0').exists()


def test_a_rerun_and_an_install_with_nothing_old_do_nothing(tmp_path: Path) -> None:
    _supplied(tmp_path)
    _env(tmp_path, OLD_DET)
    assert _run(tmp_path).returncode == 0
    snapshot = sorted(
        (p.relative_to(tmp_path), p.read_bytes()) for p in tmp_path.rglob('*') if p.is_file()
    )
    again = _run(tmp_path)
    assert again.returncode == 0
    assert again.stderr == ''
    assert snapshot == sorted(
        (p.relative_to(tmp_path), p.read_bytes()) for p in tmp_path.rglob('*') if p.is_file()
    )
    empty = tmp_path / 'fresh'
    empty.mkdir()
    assert _run(empty).returncode == 0


def test_the_installer_runs_the_step_in_the_dry_run_and_the_real_branch_after_the_env_upgrade() -> (
    None
):
    text = (REPO_ROOT / 'setup-openprocessor.sh').read_text()
    env_step = text.index('migrate_retired_env "$ENV_FILE" --dry-run')
    assert text.index('migrate_model_renames', env_step) > env_step
    assert text.count('migrate_model_renames "$(dirname -- "$ENV_FILE")"') == 2
    assert '--dry-run' in text.split('migrate_model_renames', 2)[1].split('\n', 1)[0]


def test_the_computed_list_in_managed_env_gets_the_new_names_too(tmp_path: Path) -> None:
    """A renamed .env copy that differs from managed.env's old names would be kept as a person's override."""
    _env(tmp_path, f'yolo,{OLD_DET}')
    managed = tmp_path / '.install' / 'managed.env'
    managed.parent.mkdir()
    managed.write_text(f'OP_MODEL_PRELOAD=yolo,{OLD_DET}\n')
    assert _run(tmp_path).returncode == 0
    assert managed.read_text() == f'OP_MODEL_PRELOAD=yolo,{NEW_DET}\n'
