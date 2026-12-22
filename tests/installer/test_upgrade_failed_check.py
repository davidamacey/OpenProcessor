"""An upgrade that stops at a check leaves the install exactly as it was, and the next run can back it up.

Found upgrading a real install: the image check refused (`image ... is neither local nor pullable`), but by then
`.env` and `managed.env` named the new image tag and `state.json` the new version. A plain `openprocessor start`
then ran the new images against the old schema, and the re-run's pre-upgrade backup (which reads the images
from the install's own `.env`) ran the NEW image against the old database and refused (`schema_not_current`).
The rule: every check that can refuse runs before the new configuration is final; a stop before the new
version is started puts the files, `.env`, `managed.env` and `state.json` back from the backup taken first.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from installer_harness import PROJECT, add_release, install, installed_version
from test_image_tag_mode import _local_images


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

NEXT = 'v9.9.10'
OLD_TAG = 'oldtag'
NEW_TAG = 'newtag'
REPO = 'opinst'
# the run's own bookkeeping: a log, a lock and the verified release unpacked for this run
VOLATILE = (
    'backups/',
    '.install/install.log',
    '.install/lock',
    '.install/staging/',
    '.install/timings-',
)


def _tree(inst: Path) -> dict[str, bytes]:
    """Every file of the install (bytes), without the run's own bookkeeping."""
    return {
        rel: p.read_bytes()
        for p in sorted(inst.rglob('*'))
        if p.is_file() and not (rel := str(p.relative_to(inst))).startswith(VOLATILE)
    }


def _tag_install(shimmed: Shimmed, tmp_path: Path):
    """v9.9.9 installed from local images of OLD_TAG, v9.9.10 published, nothing yet built for NEW_TAG."""
    _local_images(shimmed, REPO, OLD_TAG)
    first = install(shimmed, '--image-tag', OLD_TAG, OP_IMAGE_REPO=REPO)
    assert first.returncode == 0, first.stderr[-1500:]
    add_release(shimmed, tmp_path, NEXT)
    return shimmed.root / 'inst'


def _upgrade(shimmed: Shimmed, *extra: str):
    return install(
        shimmed, '--version', NEXT, '--yes', '--image-tag', NEW_TAG, *extra, OP_IMAGE_REPO=REPO
    )


def test_a_failed_image_check_leaves_env_managed_env_and_state_untouched(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    inst = _tag_install(shimmed, tmp_path)
    before = _tree(inst)
    assert f'OP_IMAGE_TAG={OLD_TAG}' in (inst / '.env').read_text()
    done = _upgrade(shimmed)
    text = done.stderr + done.stdout
    assert done.returncode == 7, text[-2000:]
    assert 'is not present locally' in text
    after = _tree(inst)
    for rel in ('.env', '.install/managed.env', '.install/state.json'):
        assert after[rel] == before[rel], rel
    assert after == before
    assert installed_version(inst) != NEXT
    assert 'put back' in text
    assert f'OP_IMAGE_TAG={OLD_TAG}' in (inst / '.env').read_text()


def test_a_refusal_after_the_files_changed_puts_them_back_too(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    """The GPU step refuses after the release files and .env were written; this run had stopped the running
    services for it, and starts the previous version's services again."""
    inst = _tag_install(shimmed, tmp_path)
    shimmed.containers([(PROJECT, str(inst.resolve()), f'{PROJECT}-api', '')])
    before = _tree(inst)
    done = _upgrade(shimmed, '--cpu')
    text = done.stderr + done.stdout
    assert done.returncode == 4, text[-2000:]
    assert _tree(inst) == before
    assert 'put back' in text
    assert 'stay stopped' not in text
    assert 'started again' in text


def test_the_next_run_backs_up_with_the_installed_images_and_upgrades(
    shimmed: Shimmed, tmp_path: Path
) -> None:
    inst = _tag_install(shimmed, tmp_path)
    shimmed.flag('postgres_container')
    assert _upgrade(shimmed).returncode == 7
    (shimmed.state / 'run_env.log').unlink(missing_ok=True)
    _local_images(shimmed, REPO, NEW_TAG)
    done = _upgrade(shimmed)
    assert done.returncode == 0, (done.stderr + done.stdout)[-2000:]
    dumps = [
        ln
        for ln in (shimmed.state / 'run_env.log').read_text().splitlines()
        if ln.startswith('run ')
    ]
    assert dumps
    # the file the backup worker ran with named the installed tag, not the one this upgrade installs
    assert dumps[0].endswith(f'envfile_tag={OLD_TAG}'), dumps
    assert installed_version(inst) == NEXT
    assert f'OP_IMAGE_TAG={NEW_TAG}' in (inst / '.env').read_text()
