"""A backup is published whole or not at all.

`backup_install` copies into `.install/backup-partial` and moves the finished copy to `backups/<timestamp>` in one
step, so a `backups/` directory that exists is complete: a stop part way (a kill for memory, say) leaves nothing
that `--rollback` or a resumed upgrade could mistake for a way back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from installer_harness import add_release, install


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

NEXT = 'v9.9.10'


def test_a_backup_is_published_whole_or_not_at_all(shimmed: Shimmed, tmp_path: Path) -> None:
    """A copy a kill left half done lives outside backups/: it is never mistaken for a way back."""
    shimmed.flag('postgres_container')
    add_release(shimmed, tmp_path, NEXT)
    assert install(shimmed).returncode == 0
    inst = shimmed.root / 'inst'
    stale = inst / '.install' / 'backup-partial'
    (stale / '.install').mkdir(parents=True)
    (stale / 'junk').write_text('half a copy')
    done = install(shimmed, '--version', NEXT, '--yes')
    assert done.returncode == 0, done.stderr[-2500:]
    (backup,) = (inst / 'backups').iterdir()
    assert not (backup / 'junk').exists()
    assert (backup / '.env').is_file()
    assert not stale.exists()
