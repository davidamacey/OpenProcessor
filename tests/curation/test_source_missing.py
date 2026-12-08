"""Image routes answer a typed ``source_missing`` when the source is unreachable (#405).

A bare ``404 image missing`` left the frontend unable to say *why* a tile was
blank. The answer now carries ``error: source_missing``, the root's alias name
and whether the root itself is mounted, and never a host path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from curation.derived_fakes import IMAGE_ID
from curation.picture_world import PictureWorld, picture_client
from src.config import CurationConfig
from src.services.curation import image_serving


if TYPE_CHECKING:
    from pathlib import Path

    import pytest
    from fastapi.testclient import TestClient


def _client(
    monkeypatch: pytest.MonkeyPatch, cfg: CurationConfig, items: dict[str, dict[str, Any]]
) -> TestClient:
    monkeypatch.setattr(image_serving, 'get_curation_config', lambda: cfg)
    return picture_client(PictureWorld({}, items), monkeypatch)


def test_missing_file_under_mounted_root(
    monkeypatch: pytest.MonkeyPatch, photo_front: Any, derived_engine: Any
) -> None:
    cfg = CurationConfig(source_root=photo_front.root)
    items = {
        'gone': {
            'image_id': IMAGE_ID,
            'image_path': str(photo_front.root / 'x.jpg'),
            'bbox_norm': [0, 0, 1, 1],
        }
    }
    r = _client(monkeypatch, cfg, items).get('/curation/projects/default/crops/gone/thumbnail')
    assert r.status_code == 404, r.text
    detail = r.json()['detail']
    assert detail['error'] == 'source_missing'
    assert detail['alias'] == 'source_root'
    assert detail['root_mounted'] is True
    assert derived_engine.calls == []


def test_unmounted_alias_root_is_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, photo_front: Any, derived_engine: Any
) -> None:
    gone_root = tmp_path / 'not_mounted'
    cfg = CurationConfig(source_root=photo_front.root, source_path_aliases={'archive': gone_root})
    items = {
        'off': {
            'image_id': IMAGE_ID,
            'image_path': str(gone_root / 'a.jpg'),
            'bbox_norm': [0, 0, 1, 1],
        }
    }
    r = _client(monkeypatch, cfg, items).get('/curation/projects/default/crops/off/thumbnail')
    assert r.status_code == 404, r.text
    detail = r.json()['detail']
    assert detail['error'] == 'source_missing'
    assert detail['alias'] == 'archive'
    assert detail['root_mounted'] is False
    assert str(tmp_path) not in detail['message']
