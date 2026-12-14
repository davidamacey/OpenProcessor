"""``scripts/dev/compare_screens.py``: the iOS screen sweep against the committed references."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from PIL import Image

from scripts.dev import compare_screens as cs


if TYPE_CHECKING:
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


def test_main_exit_codes(pair: tuple[Path, Path], tmp_path: Path) -> None:
    run, reference = pair
    args = ['--run', str(run), '--reference', str(reference)]
    assert cs.main(args) == 0
    _picture(run, 'b_portrait.png', (0, 0, 0))
    assert cs.main(args) == 1
    assert cs.main(['--run', str(run), '--reference', str(tmp_path / 'nowhere')]) == 2


def test_nothing_compared_is_not_measured(tmp_path: Path) -> None:
    run = _folder(tmp_path, 'run', cs.SIM_INFO)
    reference = _folder(tmp_path, 'reference', cs.REFERENCE_INFO)
    assert cs.main(['--run', str(run), '--reference', str(reference)]) == 2


def test_update_writes_the_references_and_replaces_the_old_ones(pair: tuple[Path, Path]) -> None:
    run, reference = pair
    (run / 'b_portrait.png').unlink()
    _picture(run, 'a_portrait.png', (99, 99, 99))
    assert cs.update(run, reference) == 1
    assert sorted(p.name for p in reference.glob('*.png')) == ['a_portrait.png']
    assert json.loads((reference / cs.REFERENCE_INFO).read_text()) == {
        **SIM,
        'scroll_dependent': [],
    }
    assert cs.compare(run, reference).ok


def _scroll_dependent(reference: Path, *prefixes: str) -> None:
    (reference / cs.REFERENCE_INFO).write_text(
        json.dumps({**SIM, 'scroll_dependent': list(prefixes)})
    )


def test_a_scroll_dependent_picture_is_not_compared_pixel_by_pixel(pair: tuple[Path, Path]) -> None:
    run, reference = pair
    _scroll_dependent(reference, 'b_')
    _picture(run, 'b_portrait.png', (0, 0, 0))
    assert cs.compare(run, reference).ok


def test_a_scroll_dependent_picture_is_still_checked_for_existence_and_size(
    pair: tuple[Path, Path],
) -> None:
    run, reference = pair
    _scroll_dependent(reference, 'b_')
    _picture(run, 'b_portrait.png', (200, 200, 200), size=(61, 120))
    assert cs.compare(run, reference).resized == ['b_portrait.png']
    (run / 'b_portrait.png').unlink()
    assert cs.compare(run, reference).missing == ['b_portrait.png']


def test_a_malformed_scroll_dependent_list_is_not_comparable(pair: tuple[Path, Path]) -> None:
    run, reference = pair
    (reference / cs.REFERENCE_INFO).write_text(json.dumps({**SIM, 'scroll_dependent': 'b_'}))
    with pytest.raises(cs.NotComparableError):
        cs.compare(run, reference)


def test_update_keeps_the_scroll_dependent_list(pair: tuple[Path, Path]) -> None:
    run, reference = pair
    _scroll_dependent(reference, 'b_')
    cs.update(run, reference)
    assert json.loads((reference / cs.REFERENCE_INFO).read_text())['scroll_dependent'] == ['b_']
