"""What a phone gate starts from (scripts/dev/phone_gate.py ``seed``, ``account``, ``old`` and ``junit``): the seed
holds the names the gate's own source asks for, the account file is private, the last release comes from its tag, and
a step that did not run is a failure. ffmpeg, ExifTool and git run for real; the photos are made here."""

from __future__ import annotations

import ast
import datetime as dt
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET  # nosec B405  reads a file this test wrote
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts.dev import _phone_gate_old, _phone_gate_seed, phone_gate
from scripts.dev._phone_gate_report import PLATFORMS, gate_steps


REPO = Path(__file__).resolve().parents[2]
E2E = REPO / 'phone' / 'e2e'
sys.path.insert(0, str(E2E))
android_gate = importlib.import_module('android_gate')
ios_gate = importlib.import_module('ios_gate')


GATES = {'ios': ios_gate.IosGate, 'android': android_gate.AndroidGate}
FILM_BYTES = 2_000_000
PASSWORD = 'not-a-real-password-7731'


def files(folder: Path) -> dict[str, Path]:
    found = [f for f in folder.rglob('*') if f.is_file()]
    assert len({f.name for f in found}) == len(found), 'the gates keep files by name'
    return {f.name: f for f in found}


def named_by_the_gate(platform: str) -> set[str]:
    """The media file names written out in the gate's source."""
    tree = ast.parse((E2E / f'{platform}_gate.py').read_text())
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and re.fullmatch(r'\w+\.(jpg|mp4|mov)', node.value)
    }


@pytest.fixture(scope='module')
def photos(tmp_path_factory: pytest.TempPathFactory) -> Path:
    source = tmp_path_factory.mktemp('photos')
    for number in range(40):
        Image.new('RGB', (64, 48), (number * 6, 80, 200 - number * 4)).save(
            source / f'{number:012}.jpg'
        )
    return source


@pytest.fixture(scope='module')
def seeds(photos: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    made = {}
    for platform in PLATFORMS:
        out = tmp_path_factory.mktemp(f'seed-{platform}') / 'seed'
        assert (
            phone_gate.main(
                [
                    *('seed', '--platform', platform, '--source', str(photos)),
                    *('--out', str(out), '--film-bytes', str(FILM_BYTES)),
                ]
            )
            == 0
        )
        made[platform] = out
    return made


@pytest.mark.parametrize('platform', PLATFORMS)
def test_the_seed_holds_every_file_the_gate_names(seeds: dict[str, Path], platform: str) -> None:
    named = named_by_the_gate(platform)
    assert named, 'the gate names no file any more: this test proves nothing'
    assert named <= {name for folder in seeds[platform].iterdir() for name in files(folder)}


def test_the_iphone_seed_passes_the_gates_own_check(seeds: dict[str, Path]) -> None:
    seed = seeds['ios']
    ios_gate.check_seed(seed)
    first = files(seed / 'ios_first')
    stills = sorted(n for n in first if n.startswith('IMG_'))
    assert len(stills) > ios_gate.TRASHED_IN_THE_LIBRARY
    # one Live Photo, and two more photos the run turns into HEIC
    assert [n for n in first if n.endswith('.mov')] == ['LIVE_0.mov']
    assert 'LIVE_0.jpg' in first
    assert len(list((seed / 'upgrade_later').rglob('*.jpg'))) == 2
    # the gate hearts, edits and deletes the oldest photos, and takes them to be the first names
    taken = [
        subprocess.run(
            ['exiftool', '-s3', '-DateTimeOriginal', str(first[name])],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
        for name in [*stills, 'LIVE_0.jpg']
    ]
    assert taken == sorted(taken)
    ids = {
        subprocess.run(
            ['exiftool', '-s3', '-ContentIdentifier', str(first[name])],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout.strip()
        for name in ('LIVE_0.jpg', 'LIVE_0.mov')
    }
    assert len(ids) == 1
    assert ids != {''}


def test_the_android_seed_gives_each_step_the_files_it_counts(seeds: dict[str, Path]) -> None:
    seed = seeds['android']
    source = (E2E / 'android_gate.py').read_text()
    [left] = [
        ast.literal_eval(node)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.List) and node.elts and isinstance(node.elts[0], ast.Constant)
    ]
    assert sorted(files(seed / 'later')) == left
    assert 'held + 3' in source
    assert len(files(seed / 'upgrade_later')) == 3
    # an edit is another picture under the same album and name
    [edited] = [f for f in (seed / 'edited').rglob('*') if f.is_file()]
    original = seed / 'first' / edited.relative_to(seed / 'edited')
    assert original.read_bytes() != edited.read_bytes()
    everything = [f.read_bytes() for f in seed.rglob('*') if f.is_file()]
    assert len(set(everything)) == len(everything)
    # all but the new photos are old enough for the free-up step (7 days)
    week_ago = (dt.datetime.now(dt.UTC) - dt.timedelta(days=8)).timestamp()
    for file in [*(seed / 'first').rglob('*'), edited]:
        assert file.is_dir() or file.stat().st_mtime < week_ago, file
    motion = files(seed / 'first')['MOTION_000MP.jpg'].read_bytes()
    assert motion.startswith(b'\xff\xd8')
    assert b'MotionPhoto' in motion
    assert motion.rfind(b'ftyp') > motion.find(b'MotionPhoto')


def test_the_large_film_is_about_the_size_asked_for(tmp_path: Path) -> None:
    dest = tmp_path / 'BIGFILM_1.mp4'
    _phone_gate_seed._large_film(dest, dt.datetime.now(dt.UTC), 40_000_000)
    assert 30_000_000 < dest.stat().st_size < 50_000_000


def test_a_full_disk_is_refused_before_the_film_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, 'disk_usage', lambda _: SimpleNamespace(free=10**9))
    dest = tmp_path / 'BIGFILM_1.mp4'
    with pytest.raises(SystemExit, match='bytes free'):
        _phone_gate_seed._large_film(dest, dt.datetime.now(dt.UTC), 900_000_000)
    assert not dest.exists()


def test_a_seed_is_not_written_over_another(tmp_path: Path, photos: Path) -> None:
    (tmp_path / 'kept').write_text('x')
    with pytest.raises(SystemExit, match='not empty'):
        _phone_gate_seed.make_seed('ios', photos, tmp_path)


# -- the account ------------------------------------------------------------------------------------------------


def test_the_account_file_is_private_and_the_password_is_said_nowhere(tmp_path: Path) -> None:
    keys, install, out = tmp_path / 'keys', tmp_path / 'install', tmp_path / 'account'
    keys.mkdir()
    (install / 'secrets' / 'tls-ca').mkdir(parents=True)
    (keys / 'owner.email').write_text('owner@round.example\n')
    (keys / 'owner.password').write_text(PASSWORD + '\n')
    (install / 'secrets' / 'tls-ca' / 'ca.pem').write_text('a certificate\n')
    command = [sys.executable, '-m', 'scripts.dev.phone_gate', 'account', '--install', str(install)]
    command += ['--keys', str(keys), '--base-url', 'https://localhost:5284', '--out', str(out)]
    done = subprocess.run(
        command, cwd=REPO, capture_output=True, text=True, timeout=120, check=False, umask=0
    )
    assert done.returncode == 0, done.stderr
    assert PASSWORD not in done.stdout + done.stderr
    assert not any(PASSWORD in word for word in command)
    account = json.loads((out / 'account.json').read_text())
    assert account == {
        'base_url': 'https://localhost:5284',
        'email': 'owner@round.example',
        'password': PASSWORD,
        'ca': 'ca.pem',
    }
    assert (out / account['ca']).read_text() == 'a certificate\n'
    assert out.stat().st_mode & 0o777 == 0o700
    for name in ('account.json', 'ca.pem'):
        assert (out / name).stat().st_mode & 0o777 == 0o600, name


# -- the last release -------------------------------------------------------------------------------------------


def git(root: Path, *args: str) -> None:
    subprocess.run(
        ['git', '-C', str(root), '-c', 'user.name=t', '-c', 'user.email=t@t', *args],
        check=True,
        capture_output=True,
        timeout=60,
        env={k: v for k, v in os.environ.items() if not k.startswith('GIT_')},
    )


@pytest.fixture
def released(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository with a tag v0.7.0 and a build host that is a script of this test."""
    root = tmp_path / 'repo'
    for name in ('phone/ios/project.yml', 'native/Cargo.toml', 'contracts/api.json', 'src/a.py'):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text('released\n')
    for name in _phone_gate_old.ANDROID_FROM_THIS_TREE:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text('build\n')
    host = root / 'scripts' / 'dev' / 'mac_build.sh'
    host.parent.mkdir(parents=True)
    host.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s\\n" "$*" >> mac_build.calls\n'
        'while [[ $1 != --results ]]; do shift; done\n'
        'mkdir -p "$2"; for apk in ${APKS-app.apk test.apk}; do echo built > "$2/$apk"; done\n'
    )
    host.chmod(0o755)
    subprocess.run(['git', 'init', '-q', str(root)], check=True, timeout=60)
    git(root, 'add', '-A')
    git(root, '-c', 'commit.gpgsign=false', 'commit', '-q', '-m', 'release')
    git(root, '-c', 'tag.gpgsign=false', 'tag', 'v0.7.0')
    (root / 'phone/ios/project.yml').write_text('this tree\n')
    monkeypatch.setattr(_phone_gate_old, 'REPO', root)
    return root


def test_the_iphone_gets_the_source_of_the_tag_once(released: Path, tmp_path: Path) -> None:
    cache, out = tmp_path / 'cache', tmp_path / 'work' / 'old'
    entry = _phone_gate_old.build_old('ios', 'v0.7.0', cache, out, 'mac', 60)
    assert (out / 'phone/ios/project.yml').read_text() == 'released\n'
    assert (out / 'native/Cargo.toml').is_file()
    assert not (out / 'src').exists()
    (entry / 'kept').write_text('x')
    assert _phone_gate_old.build_old('ios', 'v0.7.0', cache, out, 'mac', 60) == entry
    assert (out / 'kept').is_file()
    assert not (released / 'mac_build.calls').exists()


def test_android_apks_are_built_on_the_mac_from_the_tag_and_kept(
    released: Path, tmp_path: Path
) -> None:
    cache, out = tmp_path / 'cache', tmp_path / 'work' / 'old'
    for _ in range(2):
        _phone_gate_old.build_old('android', 'v0.7.0', cache, out, 'mac', 60)
    assert sorted(f.name for f in out.iterdir()) == ['app.apk', 'test.apk']
    [call] = (released / 'mac_build.calls').read_text().splitlines()
    assert 'phone/android/scripts/build_old.sh --tree ../inputs/old_src' in call
    assert '--input old_src=' in call


def test_a_build_without_both_apks_is_refused_and_not_kept(
    released: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('APKS', 'app.apk')
    with pytest.raises(SystemExit, match=r"missing \['test\.apk'\]"):
        _phone_gate_old.build_old('android', 'v0.7.0', tmp_path / 'c', tmp_path / 'old', 'mac', 60)
    assert not list((tmp_path / 'c').glob('android-*'))


def test_a_checkout_without_the_tag_is_refused(released: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r'no tag v0\.6\.9'):
        _phone_gate_old.build_old('ios', 'v0.6.9', tmp_path / 'c', tmp_path / 'old', 'mac', 60)


# -- one case per step ------------------------------------------------------------------------------------------


@pytest.mark.parametrize('platform', PLATFORMS)
def test_the_steps_read_from_the_source_are_the_steps_a_run_runs(platform: str) -> None:
    run = [name[5:] for name in vars(GATES[platform]) if name.startswith('step_')]
    assert run
    assert gate_steps(platform) == run


def junit(
    tmp_path: Path, platform: str, rows: list[dict[str, object]] | None
) -> tuple[int, dict[str, str]]:
    """The exit code and, for each case of the file, what its failure said ('' when it passed)."""
    results, out = tmp_path / 'results', tmp_path / 'gate.xml'
    results.mkdir(exist_ok=True)
    if rows is not None:
        (results / 'steps.json').write_text(json.dumps(rows))
    command = ['junit', '--platform', platform, '--results', str(results), '--out', str(out)]
    code = phone_gate.main(command)
    cases = {}
    for case in ET.parse(out).getroot().iter('testcase'):
        failure = case.find('failure')
        cases[str(case.get('name'))] = '' if failure is None else str(failure.get('message'))
    return code, cases


def passed(platform: str) -> list[dict[str, object]]:
    return [{'step': step, 'ok': True, 'seconds': 3} for step in gate_steps(platform)]


@pytest.mark.parametrize('platform', PLATFORMS)
def test_a_run_of_every_step_passes(tmp_path: Path, platform: str) -> None:
    code, cases = junit(tmp_path, platform, passed(platform))
    assert code == 0
    assert list(cases) == gate_steps(platform)
    assert set(cases.values()) == {''}


@pytest.mark.parametrize('platform', PLATFORMS)
def test_a_step_that_did_not_run_fails(tmp_path: Path, platform: str) -> None:
    code, cases = junit(tmp_path, platform, passed(platform)[:-1])
    assert code == 1
    assert cases[gate_steps(platform)[-1]] == 'did not run'


@pytest.mark.parametrize('rows', [None, []])
def test_a_run_of_no_step_fails_every_step(
    tmp_path: Path, rows: list[dict[str, object]] | None
) -> None:
    code, cases = junit(tmp_path, 'ios', rows)
    assert code == 1
    assert list(cases) == gate_steps('ios')
    assert all(cases.values())


def test_a_failed_step_and_an_unknown_one_fail(tmp_path: Path) -> None:
    rows = passed('android')
    rows[0] = {'step': rows[0]['step'], 'ok': False, 'error': 'AssertionError: no code'}
    code, cases = junit(tmp_path, 'android', [*rows, {'step': 'of_another_tree', 'ok': True}])
    assert code == 1
    assert cases[str(rows[0]['step'])] == 'AssertionError: no code'
    assert 'does not have' in cases['of_another_tree']
