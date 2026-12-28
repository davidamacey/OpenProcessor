"""The last release's apps for the gates' upgrade step, built from its tag. iOS takes the tag's source tree (the gate
builds it beside this tree's app). Android takes two APKs, built on the Mac with this tree's ``PairingGateTest``
(phone/android/scripts/build_old.sh). Both are kept by the tag's commit, so a release is built once.

Documentation: https://git-scm.com/docs/git-archive; the ``data`` filter of ``tarfile``
(https://docs.python.org/3/library/tarfile.html#extraction-filters).
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess  # nosec B404  fixed argument lists, no shell
import tarfile
from pathlib import Path
from typing import Final


REPO: Final = Path(__file__).resolve().parents[2]
# what a build of the phone apps reads; the Rust workspace was renamed between releases
SOURCE_PATHS: Final = ('phone', 'engine', 'native', 'contracts')
# what of this tree goes into the Android build of the old one
ANDROID_FROM_THIS_TREE: Final = (
    'phone/android/scripts/build_old.sh',
    'phone/android/app/src/androidTest/java/io/github/davidamacey/cropwright/PairingGateTest.kt',
)
APKS: Final = ('app.apk', 'test.apk')


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603 B607  fixed argument list, no shell
        ['git', *args], cwd=REPO, capture_output=True, text=True, timeout=300, check=False
    )


def cache_name(platform: str, tag: str) -> tuple[str, str]:
    """``(name of the cache entry, commit of the tag)``."""
    done = _git('rev-parse', '--verify', f'{tag}^{{commit}}')
    if done.returncode != 0:
        raise SystemExit(f'phone gate: this checkout has no tag {tag} (git fetch --tags)')
    commit = done.stdout.strip()
    name = f'{platform}-{commit[:12]}'
    if platform == 'android':
        digest = hashlib.sha256()
        for path in ANDROID_FROM_THIS_TREE:
            digest.update((REPO / path).read_bytes())
        name += f'-{digest.hexdigest()[:12]}'
    return name, commit


def _source(commit: str, dest: Path) -> None:
    paths = [p for p in SOURCE_PATHS if _git('cat-file', '-e', f'{commit}:{p}').returncode == 0]
    dest.mkdir(parents=True)
    archive = dest.with_suffix('.tar')
    done = _git('archive', '--format=tar', f'--output={archive}', commit, '--', *paths)
    if done.returncode != 0:
        raise SystemExit(f'phone gate: git archive failed: {done.stderr[-400:]}')
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter='data')
    archive.unlink()


def _android_apks(source: Path, dest: Path, work: Path, host: str, timeout_s: int) -> None:
    command = ['scripts/dev/mac_build.sh', '--host', host, '--timeout', str(timeout_s)]
    command += ['--results', str(work), '--input', f'old_src={source}', 'r3-android-old']
    command += ['phone/android/scripts/build_old.sh', '--tree', '../inputs/old_src']
    done = subprocess.run(  # nosec B603  fixed argument list, no shell
        command, cwd=REPO, timeout=timeout_s + 900, check=False
    )
    missing = [apk for apk in APKS if not (work / apk).is_file()]
    if done.returncode != 0 or missing:
        raise SystemExit(
            f'phone gate: the build of the last release exited {done.returncode}, missing {missing}'
        )
    dest.mkdir()
    for apk in APKS:
        shutil.copy(work / apk, dest / apk)


def build_old(platform: str, tag: str, cache: Path, out: Path, host: str, timeout_s: int) -> Path:
    """Makes ``out`` a link to what the gate's ``--old`` takes, building it into ``cache`` when it is not there."""
    name, commit = cache_name(platform, tag)
    cache = cache.resolve()
    entry = cache / name
    if not entry.is_dir():
        work = cache / f'.{name}.work'
        shutil.rmtree(work, ignore_errors=True)
        _source(commit, work / 'source')
        if platform == 'ios':
            (work / 'source').rename(entry)
        else:
            _android_apks(work / 'source', work / 'apks', work / 'results', host, timeout_s)
            (work / 'apks').rename(entry)
        shutil.rmtree(work)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    out.symlink_to(entry)
    return entry
