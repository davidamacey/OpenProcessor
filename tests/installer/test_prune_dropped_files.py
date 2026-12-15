"""An upgrade removes the files the new release no longer ships.

``install_staged`` copies the new release over the install and removes nothing, so an upgraded install kept
every file a release dropped (the 0.7.0 root overlays beside the moved ones, ``onnx_assets/``, shell
libraries): the backup then copied stale overlays and a person could run a script the release had removed.
``prune_dropped_files`` removes "installed manifest minus staged manifest", and nothing else.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from installer_harness import SCRIPT


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

# From the 0.7.0 manifest against the 0.8.0 one (docs/design/v080_rust/26_code_and_layout_audit.md, finding L5),
# plus the five overlays that moved to deploy/compose.
OLD_MANIFEST = """\
# release manifest
setup-openprocessor.sh\texec
docker-compose.yml
docker-compose.home-backup-nas.yml\toptional
docker-compose.home-data-dir.yml\toptional
docker-compose.data-dir.yml\toptional
docker-compose.home.yml\toptional
export/build_pe_trt.sh
scripts/lib/download.sh
scripts/lib/keep.sh
scripts/lib/trt_engine_batch.tsv
onnx_assets/**\toptional
monitoring/**\toptional
config/mine.yml\tpreserve
"""
NEW_MANIFEST = """\
setup-openprocessor.sh\texec
docker-compose.yml
deploy/compose/docker-compose.data-dir.yml\toptional
deploy/compose/docker-compose.home.yml\toptional
scripts/lib/keep.sh
monitoring/**\toptional
"""
OLD_FILES = (
    'setup-openprocessor.sh',
    'docker-compose.yml',
    'docker-compose.home-backup-nas.yml',
    'docker-compose.home-data-dir.yml',
    'docker-compose.data-dir.yml',
    'docker-compose.home.yml',
    'export/build_pe_trt.sh',
    'scripts/lib/download.sh',
    'scripts/lib/keep.sh',
    'scripts/lib/trt_engine_batch.tsv',
    'onnx_assets/a/model.onnx',
    'onnx_assets/readme.txt',
    'monitoring/prometheus.yml',
    'config/mine.yml',
    # not in any manifest: the person's own files stay
    '.env',
    'docker-compose.local.yml',
    'docker-compose.source-roots.yml',
    'scripts/lib/my_own_helper.sh',
)
DROPPED = {
    'docker-compose.home-backup-nas.yml',
    'docker-compose.home-data-dir.yml',
    'docker-compose.data-dir.yml',
    'docker-compose.home.yml',
    'export/build_pe_trt.sh',
    'scripts/lib/download.sh',
    'scripts/lib/trt_engine_batch.tsv',
    'onnx_assets/a/model.onnx',
    'onnx_assets/readme.txt',
}


def _tree(tmp_path: Path) -> tuple[Path, Path]:
    inst = tmp_path / 'inst'
    staging = tmp_path / 'staging'
    inst.mkdir()
    staging.mkdir()
    (inst / 'release-manifest.txt').write_text(OLD_MANIFEST)
    (staging / 'release-manifest.txt').write_text(NEW_MANIFEST)
    for rel in OLD_FILES:
        (inst / rel).parent.mkdir(parents=True, exist_ok=True)
        (inst / rel).write_text(rel)
    return inst, staging


def _prune(shimmed: Shimmed, inst: Path, staging: Path, *, dry_run: bool = False):
    script = (
        f'OP_SOURCE_ONLY=1 source "{SCRIPT}"; OP_DIR="{inst}"; OP_DRY_RUN={int(dry_run)}; '
        f'prune_dropped_files "{staging}"'
    )
    return subprocess.run(
        ['bash', '-c', script],
        check=False,
        cwd=str(shimmed.root),
        env=shimmed.env(),
        capture_output=True,
        text=True,
        timeout=60,
        start_new_session=True,
    )


def _present(inst: Path) -> set[str]:
    return {str(p.relative_to(inst)) for p in inst.rglob('*') if p.is_file()}


def test_exactly_the_files_the_new_manifest_drops_are_removed(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    inst, staging = _tree(tmp_path)
    done = _prune(shimmed, inst, staging)
    assert done.returncode == 0, done.stderr
    expected = (set(OLD_FILES) - DROPPED) | {'release-manifest.txt'}
    assert _present(inst) == expected


def test_a_folder_the_removal_emptied_goes_too(shimmed: Shimmed, tmp_path: Path) -> None:
    inst, staging = _tree(tmp_path)
    _prune(shimmed, inst, staging)
    assert not (inst / 'onnx_assets').exists()
    assert not (inst / 'export').exists()
    assert (inst / 'scripts' / 'lib').is_dir()


def test_a_dry_run_lists_the_files_and_removes_none(shimmed: Shimmed, tmp_path: Path) -> None:
    inst, staging = _tree(tmp_path)
    done = _prune(shimmed, inst, staging, dry_run=True)
    assert done.returncode == 0, done.stderr
    assert _present(inst) == set(OLD_FILES) | {'release-manifest.txt'}
    for rel in DROPPED:
        assert rel in done.stdout + done.stderr


def test_an_install_without_a_manifest_loses_nothing(shimmed: Shimmed, tmp_path: Path) -> None:
    inst, staging = _tree(tmp_path)
    (inst / 'release-manifest.txt').unlink()
    assert _prune(shimmed, inst, staging).returncode == 0
    assert _present(inst) == set(OLD_FILES)


def test_a_manifest_path_that_leaves_the_install_is_never_followed(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    inst, staging = _tree(tmp_path)
    outside = tmp_path / 'outside.txt'
    outside.write_text('keep')
    (inst / 'release-manifest.txt').write_text(
        OLD_MANIFEST + '../outside.txt\n/etc/hostname\n.env\n'
    )
    assert _prune(shimmed, inst, staging).returncode == 0
    assert outside.read_text() == 'keep'
    assert (inst / '.env').is_file()
