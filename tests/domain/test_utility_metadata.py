"""The metadata rule that marks a photo a screen capture or a scan from what the file says about itself."""

from __future__ import annotations

import pytest

from src.domain.utility_metadata import utility_by_metadata


def _rule(**kw: object) -> str | None:
    facts: dict[str, object] = {
        'camera_make': None,
        'camera_model': None,
        'software': None,
        'file_name': None,
        'width': 4000,
        'height': 3000,
    }
    facts.update(kw)
    return utility_by_metadata(**facts)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    'name',
    [
        'Screenshot_20240101-101010.png',
        'Screenshot 2024-01-01 at 10.10.10.png',
        'Screenshot (12).png',
        'Screen Shot 2019-05-01 at 9.41.00 AM.png',
        'screen_shot_3.jpg',
        'Screen Capture 4.jpg',
        '/home/u/pics/Scan 12.jpeg',
        'C:\\Users\\u\\scan0001.jpg',
        'CamScanner 01-02-2024 10.10.jpg',
        'Scanned Document.jpg',
    ],
)
def test_a_file_named_for_a_capture_or_a_scan_is_utility(name: str) -> None:
    assert _rule(file_name=name) == 'file_name'


@pytest.mark.parametrize(
    'name', ['IMG_4821.jpg', 'Scandinavia 2019.jpg', 'scanlan_portrait.jpg', 'DSC0001.NEF']
)
def test_an_ordinary_file_name_is_not(name: str) -> None:
    assert _rule(file_name=name) is None


@pytest.mark.parametrize(
    'software', ['Snagit 2023', 'Greenshot 1.2', 'ShareX 15', 'Adobe Scan', 'CamScanner']
)
def test_a_screen_capture_or_scanner_tool_in_the_software_tag_is_utility(software: str) -> None:
    assert _rule(software=software, camera_make='SOMECAM') == 'software'


@pytest.mark.parametrize(
    'software', ['Adobe Photoshop CS5 Windows', 'picnik.com', 'Picasa', 'digiKam-1.9.0']
)
def test_a_photo_editor_in_the_software_tag_is_not(software: str) -> None:
    assert _rule(software=software) is None


def test_a_png_or_webp_with_no_camera_is_utility_but_never_a_camera_photo_or_a_jpeg() -> None:
    assert _rule(file_name='a.PNG') == 'format'
    assert _rule(file_name='a.webp') == 'format'
    assert _rule(file_name='a.png', camera_make='Canon') is None
    assert _rule(file_name='a.png', camera_model='iPhone 15') is None
    assert _rule(file_name='a.jpg') is None
    assert _rule(file_name=None) is None


def test_a_phone_screen_size_with_no_camera_is_utility_in_either_orientation() -> None:
    assert _rule(width=1179, height=2556) == 'screen_size'
    assert _rule(width=2556, height=1179) == 'screen_size'
    assert _rule(width=1179, height=2556, camera_make='Apple') is None
    assert _rule(width=1179, height=2557) is None
    assert _rule(width=640, height=480) is None
