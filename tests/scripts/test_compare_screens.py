"""``scripts/dev/compare_screens.py``: the iOS screen sweep against the committed references."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from PIL import ExifTags, Image

from scripts.dev import compare_screens as cs


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


SIM = {'device': 'iPhone 17', 'runtime': 'iOS 27.2', 'build': '24B8117'}


def _folder(root: Path, name: str, info_file: str, info: dict[str, str] | None = None) -> Path:
    folder = root / name
    folder.mkdir()
    (folder / info_file).write_text(json.dumps(info or SIM))
    return folder


def _picture(folder: Path, name: str, colour: tuple[int, int, int], size=(60, 120)) -> None:
    Image.new('RGB', size, colour).save(folder / name)


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    run = _folder(tmp_path, 'run', cs.SIM_INFO)
    reference = _folder(tmp_path, 'reference', cs.REFERENCE_INFO)
    for folder in (run, reference):
        _picture(folder, 'a_portrait.png', (10, 20, 30))
        _picture(folder, 'b_portrait.png', (200, 200, 200))
    return run, reference


def test_equal_pictures_pass(pair: tuple[Path, Path]) -> None:
    verdict = cs.compare(*pair)
    assert verdict.ok
    assert verdict.compared == 2


def test_a_changed_colour_fails_and_leaves_a_picture_of_the_difference(
    pair: tuple[Path, Path], tmp_path: Path
) -> None:
    run, reference = pair
    _picture(run, 'b_portrait.png', (200, 120, 200))
    verdict = cs.compare(run, reference, diff_dir=tmp_path / 'diff')
    assert not verdict.ok
    assert set(verdict.differing) == {'b_portrait.png'}
    assert (tmp_path / 'diff' / 'b_portrait.png').is_file()


def test_a_few_noisy_pixels_stay_within_the_budget(pair: tuple[Path, Path]) -> None:
    run, reference = pair
    with Image.open(run / 'a_portrait.png') as shot:
        noisy = shot.copy()
    for x in range(6):
        noisy.putpixel((x, 0), (255, 255, 255))  # 6 of 7,200 pixels
    noisy.save(run / 'a_portrait.png')
    assert cs.compare(run, reference).ok


def test_a_difference_under_the_channel_tolerance_is_noise(pair: tuple[Path, Path]) -> None:
    run, reference = pair
    _picture(run, 'a_portrait.png', (10 + cs.DEFAULT_CHANNEL_TOLERANCE, 20, 30))
    assert cs.compare(run, reference).ok


def test_a_missing_picture_and_an_unreferenced_picture_fail(pair: tuple[Path, Path]) -> None:
    run, reference = pair
    (run / 'b_portrait.png').unlink()
    _picture(run, 'c_portrait.png', (1, 2, 3))
    verdict = cs.compare(run, reference)
    assert verdict.missing == ['b_portrait.png']
    assert verdict.unreferenced == ['c_portrait.png']
    assert not verdict.ok


def test_a_resized_picture_fails(pair: tuple[Path, Path]) -> None:
    run, reference = pair
    _picture(run, 'a_portrait.png', (10, 20, 30), size=(61, 120))
    assert cs.compare(run, reference).resized == ['a_portrait.png']


def _tagged_as_turned(folder: Path, name: str) -> None:
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 8
    Image.new('RGB', (120, 60), (1, 2, 3)).save(folder / name, exif=exif)


def _portrait_pixels(folder: Path, name: str) -> None:
    _picture(folder, name, (1, 2, 3), size=(60, 120))


@pytest.mark.parametrize('spoil', [_tagged_as_turned, _portrait_pixels])
def test_a_landscape_picture_that_is_not_upright_fails_even_when_the_reference_has_the_same_fault(
    pair: tuple[Path, Path], spoil: Callable[[Path, str], None]
) -> None:
    run, reference = pair
    for folder in pair:
        spoil(folder, 'a_landscape.png')
    verdict = cs.compare(run, reference)
    assert verdict.sideways == ['a_landscape.png']
    assert not verdict.differing
    assert not verdict.ok
    with pytest.raises(cs.NotComparableError, match='not upright'):
        cs.update(run, reference)


def test_an_upright_landscape_picture_passes(pair: tuple[Path, Path]) -> None:
    for folder in pair:
        _picture(folder, 'a_landscape.png', (1, 2, 3), size=(120, 60))
    assert cs.compare(*pair).ok


def test_only_limits_the_comparison_to_a_prefix(pair: tuple[Path, Path]) -> None:
    run, reference = pair
    _picture(run, 'b_portrait.png', (0, 0, 0))
    (run / 'a_portrait.png').unlink()
    verdict = cs.compare(run, reference, only='b')
    assert set(verdict.differing) == {'b_portrait.png'}
    assert not verdict.missing


@pytest.mark.parametrize(
    'info',
    [
        {**SIM, 'runtime': 'iOS 27.0'},
        {**SIM, 'device': 'iPhone SE (3rd generation)'},
        {**SIM, 'build': '24A434'},
    ],
)
def test_another_device_or_runtime_is_not_comparable(tmp_path: Path, info: dict[str, str]) -> None:
    run = _folder(tmp_path, 'run', cs.SIM_INFO, info)
    reference = _folder(tmp_path, 'reference', cs.REFERENCE_INFO)
    with pytest.raises(cs.NotComparableError):
        cs.compare(run, reference)


def test_a_run_with_no_simulator_info_is_not_comparable(pair: tuple[Path, Path]) -> None:
    run, reference = pair
    (run / cs.SIM_INFO).unlink()
    with pytest.raises(cs.NotComparableError):
        cs.compare(run, reference)


def _root(tmp_path: Path, reference: Path) -> tuple[Path, Path]:
    """A references root holding the device folder, and its checksum list (what the committed list is)."""
    root = tmp_path / 'root'
    root.mkdir()
    reference.rename(root / 'run')
    listing = tmp_path / 'reference.sha256'
    cs.write_checksums(root, listing)
    return root, listing


def _main(run: Path, root: Path | None, listing: Path) -> int:
    args = ['--run', str(run), '--checksums', str(listing)]
    return cs.main(args + (['--references-root', str(root)] if root else []))


def test_main_exit_codes(pair: tuple[Path, Path], tmp_path: Path) -> None:
    run, reference = pair
    root, listing = _root(tmp_path, reference)
    assert _main(run, root, listing) == 0
    _picture(run, 'b_portrait.png', (0, 0, 0))
    assert _main(run, root, listing) == 1
    assert _main(run, tmp_path / 'nowhere', listing) == 2


def test_the_unset_variable_fails_and_names_it(
    pair: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    run, reference = pair
    _, listing = _root(tmp_path, reference)
    monkeypatch.delenv(cs.REFERENCES_ENV, raising=False)
    assert _main(run, None, listing) == 2
    assert cs.REFERENCES_ENV in capsys.readouterr().err


def test_the_variable_names_the_references_root(
    pair: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, reference = pair
    root, listing = _root(tmp_path, reference)
    monkeypatch.setenv(cs.REFERENCES_ENV, str(root))
    assert _main(run, None, listing) == 0


def test_one_changed_reference_byte_fails_on_the_checksum(
    pair: tuple[Path, Path], tmp_path: Path, capsys
) -> None:
    run, reference = pair
    root, listing = _root(tmp_path, reference)
    picture = root / 'run' / 'a_portrait.png'
    picture.write_bytes(picture.read_bytes() + b'\0')  # still the same picture, one byte longer
    assert _main(run, root, listing) == 2
    assert 'a_portrait.png' in capsys.readouterr().err


def test_a_missing_and_an_extra_reference_fail_on_the_checksum_list(
    pair: tuple[Path, Path], tmp_path: Path
) -> None:
    run, reference = pair
    root, listing = _root(tmp_path, reference)
    (root / 'run' / 'b_portrait.png').unlink()
    assert _main(run, root, listing) == 2
    _picture(root / 'run', 'b_portrait.png', (200, 200, 200))
    _picture(root / 'run', 'c_portrait.png', (1, 2, 3))
    assert _main(run, root, listing) == 2


def test_a_missing_checksum_list_fails(pair: tuple[Path, Path], tmp_path: Path) -> None:
    run, reference = pair
    root, listing = _root(tmp_path, reference)
    listing.unlink()
    assert _main(run, root, listing) == 2


def test_update_writes_the_checksum_list(pair: tuple[Path, Path], tmp_path: Path) -> None:
    run, reference = pair
    root, listing = _root(tmp_path, reference)
    _picture(run, 'a_portrait.png', (99, 99, 99))
    assert (
        cs.main(
            [
                '--run',
                str(run),
                '--references-root',
                str(root),
                '--checksums',
                str(listing),
                '--update',
            ]
        )
        == 0
    )
    assert cs.verify_checksums(root, listing) == 3  # two pictures and reference.json
    assert _main(run, root, listing) == 0


def test_nothing_compared_is_not_measured(tmp_path: Path) -> None:
    run = _folder(tmp_path, 'run', cs.SIM_INFO)
    reference = _folder(tmp_path, 'reference', cs.REFERENCE_INFO)
    root, listing = _root(tmp_path, reference)
    assert _main(run, root, listing) == 2


def test_update_writes_the_references_and_replaces_the_old_ones(pair: tuple[Path, Path]) -> None:
    run, reference = pair
    (run / 'b_portrait.png').unlink()
    _picture(run, 'a_portrait.png', (99, 99, 99))
    assert cs.update(run, reference) == 1
    assert sorted(p.name for p in reference.glob('*.png')) == ['a_portrait.png']
    assert json.loads((reference / cs.REFERENCE_INFO).read_text()) == SIM
    assert cs.compare(run, reference).ok


def test_no_list_in_the_references_exempts_a_picture_from_the_comparison(
    pair: tuple[Path, Path],
) -> None:
    run, reference = pair
    (reference / cs.REFERENCE_INFO).write_text(json.dumps({**SIM, 'scroll_dependent': ['b_']}))
    _picture(run, 'b_portrait.png', (0, 0, 0))
    assert list(cs.compare(run, reference).differing) == ['b_portrait.png']


def test_verify_checks_only_the_references(pair: tuple[Path, Path], tmp_path: Path) -> None:
    _, reference = pair
    root, listing = _root(tmp_path, reference)
    args = ['--verify', '--references-root', str(root), '--checksums', str(listing)]
    assert cs.main(args) == 0
    (root / 'run' / 'a_portrait.png').write_bytes(b'x')
    assert cs.main(args) == 2
