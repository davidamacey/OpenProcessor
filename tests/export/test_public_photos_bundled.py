"""The converters' reference photos ship in the export image: a check reads them from disk, never the network."""

# ruff: noqa: E402
from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING


EXPORT_DIR = Path(__file__).resolve().parents[2] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

from weights import public_images


if TYPE_CHECKING:
    import pytest


def test_both_photos_are_bundled_with_their_licence_notice() -> None:
    for name in public_images.NAMES.values():
        assert (public_images.PHOTO_DIR / name).is_file(), name
    notice = (public_images.PHOTO_DIR / 'README.md').read_text(encoding='utf-8')
    assert 'CC BY 4.0' in notice
    for name in public_images.NAMES.values():
        row = next((ln for ln in notice.splitlines() if ln.startswith(f'| `{name}`')), None)
        assert row is not None, f'{name} has no row in the notice'
        assert 'creativecommons.org/licenses/' in row, f'{name}: no license'
        assert 'staticflickr.com' in row, f'{name}: no Flickr URL'
        assert row.rstrip('| ').rsplit('|', 1)[-1].strip(), f'{name}: no author column'


def test_loading_them_makes_no_network_call(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError('a photo load opened a socket')

    monkeypatch.setattr(socket, 'socket', refuse)
    photos = public_images.load_bgr()
    assert set(photos) == {'street', 'faces'}
    assert all(p.ndim == 3 and p.shape[2] == 3 and p.dtype.name == 'uint8' for p in photos.values())
