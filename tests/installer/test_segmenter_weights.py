"""``scripts/lib/segmenter_weights.sh``: the three SAM 3 files are fetched against pinned hashes.

The pinned table is replaced by the hashes of tiny files, so no network and no 3 GB file is needed;
what is under test is the rule: a file that differs is never kept, a good file is kept, the token
never reaches argv, and the licence is shown and recorded.
"""

from __future__ import annotations

import hashlib
import subprocess
from typing import TYPE_CHECKING

from installer_harness import REPO_ROOT


if TYPE_CHECKING:
    from pathlib import Path

LIB = REPO_ROOT / 'scripts' / 'lib' / 'segmenter_weights.sh'
FILES = {'model.safetensors': b'weights', 'vocab.json': b'{"a": 1}', 'merges.txt': b'#v\na b\n'}


def _table(files: dict[str, bytes]) -> str:
    rows = [f'"{n}|{hashlib.sha256(b).hexdigest()}|{len(b)}"' for n, b in files.items()]
    return f'SAM3_FILES=({" ".join(rows)})'


def _sh(
    script: str, tmp_path: Path, files: dict[str, bytes] | None = None
) -> subprocess.CompletedProcess[str]:
    prelude = (
        'log_info() { echo "INFO $*"; }; log_error() { echo "ERROR $*" >&2; };'
        f'source {LIB}; {_table(files or FILES)};'
    )
    return subprocess.run(
        ['bash', '-c', prelude + script],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
        cwd=tmp_path,
    )


def _mirror(tmp_path: Path, files: dict[str, bytes] | None = None) -> Path:
    mirror = tmp_path / 'mirror'
    mirror.mkdir()
    for name, data in (files or FILES).items():
        (mirror / name).write_bytes(data)
    return mirror


def test_the_pinned_table_names_the_three_files_the_segmenter_loads() -> None:
    done = subprocess.run(
        ['bash', '-c', f'source {LIB}; printf "%s\\n" "${{SAM3_FILES[@]}}" | cut -d"|" -f1'],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert done.stdout.split() == ['model.safetensors', 'vocab.json', 'merges.txt']
    assert 'SAM3_REVISION="3c879f39826c281e95690f02c7821c4de09afae7"' in LIB.read_text()


def test_files_from_a_mirror_folder_are_checked_and_kept(tmp_path: Path) -> None:
    mirror = _mirror(tmp_path)
    done = _sh(f'fetch_segmenter_weights "{tmp_path}/cache/sam3" "{mirror}"', tmp_path)
    assert done.returncode == 0, done.stderr
    for name, data in FILES.items():
        assert (tmp_path / 'cache/sam3' / name).read_bytes() == data
    assert not list((tmp_path / 'cache/sam3').glob('*.part'))


def test_a_file_that_differs_from_its_pin_is_not_kept(tmp_path: Path) -> None:
    mirror = _mirror(tmp_path)
    (mirror / 'vocab.json').write_bytes(b'tampered')
    done = _sh(f'fetch_segmenter_weights "{tmp_path}/cache/sam3" "{mirror}"', tmp_path)
    assert done.returncode == 1
    assert 'vocab.json is not the pinned file' in done.stderr
    assert not (tmp_path / 'cache/sam3/vocab.json').exists()
    assert not list((tmp_path / 'cache/sam3').glob('*.part'))


def test_a_good_set_is_not_fetched_again(tmp_path: Path) -> None:
    mirror = _mirror(tmp_path)
    folder = f'"{tmp_path}/cache/sam3"'
    assert _sh(f'fetch_segmenter_weights {folder} "{mirror}"', tmp_path).returncode == 0
    for f in mirror.iterdir():
        f.unlink()
    done = _sh(f'fetch_segmenter_weights {folder} "{mirror}"', tmp_path)
    assert done.returncode == 0
    assert 'already' in done.stdout


def test_a_damaged_file_is_replaced(tmp_path: Path) -> None:
    mirror = _mirror(tmp_path)
    folder = tmp_path / 'cache/sam3'
    assert _sh(f'fetch_segmenter_weights "{folder}" "{mirror}"', tmp_path).returncode == 0
    (folder / 'merges.txt').write_bytes(b'damaged')
    assert _sh(f'fetch_segmenter_weights "{folder}" "{mirror}"', tmp_path).returncode == 0
    assert (folder / 'merges.txt').read_bytes() == FILES['merges.txt']


def test_no_mirror_and_no_token_is_refused_naming_the_way_out(tmp_path: Path) -> None:
    done = _sh(f'fetch_segmenter_weights "{tmp_path}/cache/sam3" "" MISSING_TOKEN_VAR', tmp_path)
    assert done.returncode == 1
    assert 'HuggingFace token' in done.stderr
    assert 'OP_SEGMENTER_WEIGHTS_SOURCE' in done.stderr


def test_the_official_url_is_pinned_to_the_revision_and_the_token_is_not_in_argv() -> None:
    text = LIB.read_text()
    assert 'resolve/${SAM3_REVISION}/' in text
    assert '-H "@${hdr}"' in text
    assert '"${!token_var}" > "$hdr"' in text
    assert '-H "Authorization' not in text


def test_the_licence_is_shown_and_recorded(tmp_path: Path) -> None:
    done = _sh(f'sam3_licence_notice; record_segmenter_licence "{tmp_path}/inst"', tmp_path)
    assert done.returncode == 0, done.stderr
    assert 'SAM License' in done.stdout
    assert 'This also covers what the apps that call your engine do with it.' in done.stdout
    assert 'huggingface.co/facebook/sam3/blob/3c879f39826c281e95690f02c7821c4de09afae7/LICENSE' in (
        done.stdout
    )
    record = tmp_path / 'inst/.install/sam3_licence_shown'
    assert 'repository facebook/sam3 revision 3c879f39' in record.read_text()
    assert 'model.safetensors sha256' in record.read_text()
    assert oct(record.stat().st_mode & 0o777) == '0o600'
