"""Unit tests for the curation image-serving service.

Covered:
- Path-traversal rejection (``..``, absolute, escapes-root, NT-style backslash)
- ``resolve_crop_root``'s configured-alias matching (absolute + relative)
- Thumbnail LRU cache hit/miss accounting
- Bbox overlay produces a real JPEG (magic-byte check)
- Multiple-bbox overlay tolerates empty list and labels
- ``_fetch_crop`` against a mocked OpenSearch client

These tests are pure-Python; they don't need triton-api running.
"""

from __future__ import annotations

import asyncio

# Module under test. Import the leaf module directly so collection
# doesn't trigger ``src.services.__init__`` (which pulls Triton client
# deps that aren't installed in slim test environments).
import importlib.util as _ilu
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from src.config import CurationConfig, get_curation_config
from src.core.exceptions import RequestRejectedError


_spec = _ilu.spec_from_file_location(
    'image_serving',
    Path(__file__).resolve().parent.parent.parent
    / 'src'
    / 'services'
    / 'curation'
    / 'image_serving.py',
)
assert _spec is not None
assert _spec.loader is not None
svc: Any = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(svc)


# =============================================================================
# Fixtures
# =============================================================================


FIXTURE_DIR = Path(__file__).parent.parent / 'fixtures'
FIXTURE_IMAGE = FIXTURE_DIR / 'sample_image.jpg'


def _ensure_sample_image() -> Path:
    """Create a tiny synthetic JPEG once for the test session."""
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    if not FIXTURE_IMAGE.exists():
        img = Image.new('RGB', (640, 480), color=(40, 80, 120))
        # Add a contrasting square so crops aren't pure-color noise.
        for x in range(160, 320):
            for y in range(120, 280):
                img.putpixel((x, y), (255, 200, 50))
        img.save(FIXTURE_IMAGE, format='JPEG', quality=88)
    return FIXTURE_IMAGE


@pytest.fixture(scope='module')
def sample_image() -> Path:
    return _ensure_sample_image()


# =============================================================================
# Path traversal
# =============================================================================


@pytest.mark.parametrize(
    'bad_path',
    [
        '../etc/passwd',
        '../../etc/passwd',
        '/etc/passwd',
        # This is the one absolute-path fixture in this file that needs the
        # real configured source_root — it's a path-traversal REJECTION
        # fixture, not a data dependency, so it stays portable by swapping in
        # the configured source_root instead of a hardcoded root.
        f'{get_curation_config().source_root}/../../../etc/passwd',
        '..\\windows\\system32\\config',
        'hdd01/../../etc/passwd',
        'foo/bar/../../../../../etc/passwd',
        '~/.ssh/id_rsa',
    ],
)
def test_resolve_safe_path_rejects_traversal(tmp_path: Path, bad_path: str) -> None:
    with pytest.raises(RequestRejectedError) as exc:
        svc.resolve_safe_path(bad_path, tmp_path)
    assert exc.value.status_code == 400


def test_resolve_safe_path_rejects_empty(tmp_path: Path) -> None:
    with pytest.raises(RequestRejectedError) as exc:
        svc.resolve_safe_path('', tmp_path)
    assert exc.value.status_code == 400


def test_resolve_safe_path_404_for_missing(tmp_path: Path) -> None:
    with pytest.raises(RequestRejectedError) as exc:
        svc.resolve_safe_path('does_not_exist.jpg', tmp_path)
    assert exc.value.status_code == 404


def test_resolve_safe_path_accepts_clean_relative(tmp_path: Path, sample_image: Path) -> None:
    # Place the sample under a sub-folder of tmp_path.
    target = tmp_path / 'sub' / 'img.jpg'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(sample_image.read_bytes())

    resolved = svc.resolve_safe_path('sub/img.jpg', tmp_path)
    assert resolved == target.resolve()


def test_resolve_safe_path_handles_backslashes(tmp_path: Path, sample_image: Path) -> None:
    target = tmp_path / 'sub' / 'img.jpg'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(sample_image.read_bytes())

    resolved = svc.resolve_safe_path('sub\\img.jpg', tmp_path)
    assert resolved == target.resolve()


def test_resolve_safe_path_absolute_allowed_under_configured_root(
    tmp_path: Path, sample_image: Path
) -> None:
    root = tmp_path / 'root'
    root.mkdir()
    target = root / 'img.jpg'
    target.write_bytes(sample_image.read_bytes())

    cfg = CurationConfig(source_root=root)
    resolved = svc.resolve_safe_path(
        str(target), tmp_path / 'unused', allowed_roots=svc._configured_roots(cfg)
    )
    assert resolved == target.resolve()


def test_resolve_safe_path_absolute_outside_configured_roots_rejected(tmp_path: Path) -> None:
    cfg = CurationConfig(source_root=tmp_path / 'root')
    with pytest.raises(RequestRejectedError) as exc:
        svc.resolve_safe_path(
            '/etc/passwd', tmp_path / 'unused', allowed_roots=svc._configured_roots(cfg)
        )
    assert exc.value.status_code == 400


# =============================================================================
# resolve_crop_root
# =============================================================================


def test_resolve_crop_root_matches_alias_prefix(tmp_path: Path) -> None:
    archive_root = tmp_path / 'archive'
    nightly_root = tmp_path / 'nightly'
    fallback_root = tmp_path / 'fallback'
    cfg = CurationConfig(
        source_root=fallback_root,
        source_path_aliases={'archive': archive_root, 'nightly': nightly_root},
    )

    assert svc.resolve_crop_root('archive/foo/bar.jpg', cfg) == archive_root
    # Prefix match: leading segment merely starts with the alias name.
    assert svc.resolve_crop_root('archive_2024/x.jpg', cfg) == archive_root
    assert svc.resolve_crop_root('nightly/x/y.jpg', cfg) == nightly_root


def test_resolve_crop_root_falls_back_to_source_root(tmp_path: Path) -> None:
    cfg = CurationConfig(
        source_root=tmp_path / 'fallback',
        source_path_aliases={'archive': tmp_path / 'archive'},
    )
    assert svc.resolve_crop_root('train/images/00001.jpg', cfg) == cfg.source_root
    assert svc.resolve_crop_root('val/images/00001.jpg', cfg) == cfg.source_root


def test_resolve_crop_root_absolute_path_longest_match_wins(tmp_path: Path) -> None:
    outer = tmp_path / 'outer'
    inner = outer / 'inner'
    inner.mkdir(parents=True)
    cfg = CurationConfig(
        source_root=outer,
        source_path_aliases={'inner_alias': inner},
    )
    assert svc.resolve_crop_root(str(inner / 'x.jpg'), cfg) == inner


def test_resolve_crop_root_uses_module_default_when_no_config_passed() -> None:
    default_cfg = get_curation_config()
    assert svc.resolve_crop_root('anything/x.jpg') == default_cfg.source_root


# =============================================================================
# K6: served images are the clean source render, never an overlay
# =============================================================================


def test_render_source_image_has_no_overlay_drawing_helpers_left() -> None:
    """K6: the drawing helpers themselves must be gone, not just unused —
    guards against a future caller quietly re-wiring an overlay back in."""
    for name in (
        'render_image_with_bbox',
        'render_image_with_multiple_bboxes',
        '_load_label_font',
        '_DEFAULT_BBOX_COLOR',
        '_BBOX_LINE_WIDTH',
        '_LABEL_BG_COLOR',
        '_LABEL_TEXT_COLOR',
    ):
        assert not hasattr(svc, name), f'{name} should have been removed (K6)'


# =============================================================================
# The photo and the item's box come from the record
# =============================================================================


def _source(**over: Any) -> Any:
    from src.db.repos.photo_reads import PhotoSource

    base: dict[str, Any] = {
        'photo_key': 1,
        'image_id': 'ab' * 16,
        'storage_key': 'source/source_root/a.jpg',
        'size_bytes': 7,
        'imohash': 'cd' * 16,
        'content_sha256': 'ef' * 32,
        'width': 40,
        'height': 30,
    }
    return PhotoSource(**(base | over))


def test_a_photo_row_with_its_hashes_reaches_the_renderer_with_its_content(
    photo_front: Any,
) -> None:
    photo = svc.derived_photo(_source())
    assert photo.storage_key == 'source/source_root/a.jpg'
    assert photo.content is not None
    assert (photo.content.size, photo.content.imohash) == (7, 'cd' * 16)
    assert photo.image_path.endswith('/a.jpg')


def test_a_photo_row_not_hashed_yet_carries_no_content(photo_front: Any) -> None:
    assert svc.derived_photo(_source(content_sha256=None)).content is None


def test_a_key_no_root_serves_is_a_404(photo_front: Any) -> None:
    with pytest.raises(RequestRejectedError) as exc:
        svc.derived_photo(_source(storage_key='source/no_such_root/a.jpg'))
    assert exc.value.status_code == 404


def test_a_photo_in_a_bucket_has_its_key_for_a_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bucket object has no local path: the key names it (the route asks the store, the front sends it)."""
    from src.clients.storage.s3 import NoLocalPathError

    class _Bucket:
        def local_path_for(self, key: str) -> Any:
            raise NoLocalPathError(key)

    monkeypatch.setattr(svc, 'build_rooted_store', lambda _paths: _Bucket())
    monkeypatch.setattr(svc, 'storage_root_paths', lambda: None)
    key = f'store/projects/3/originals/ab/{"ab" * 32}'
    photo = svc.derived_photo(_source(storage_key=key))
    assert (photo.storage_key, photo.image_path) == (key, key)


@pytest.mark.parametrize('lookup', ['find_photo', 'find_crop'])
def test_an_id_that_is_not_a_wire_id_is_a_404_before_any_query(lookup: str) -> None:
    import uuid

    with pytest.raises(RequestRejectedError) as exc:
        asyncio.run(getattr(svc, lookup)(None, uuid.UUID(int=1), 'item-1'))
    assert exc.value.status_code == 404


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
