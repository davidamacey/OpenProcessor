"""Image-serving primitives for the curation labeling pipeline.

What the picture routes still use from here: the safe path of a stored original, its source
root and the typed ``source_missing`` answer, and the item lookup. The pictures themselves (crops,
thumbnails, previews) are files the engine writes, served by
:mod:`src.services.curation.derived_files`.

Source-root configuration is data, not code — see
``src.config.curation.CurationConfig.source_root`` (the primary root)
and ``source_path_aliases`` (additional named roots, e.g. a secondary
archive or a training-corpus mount).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.clients.photo_path_keys import originals_dir
from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.clients.storage.s3 import NoLocalPathError
from src.config import CurationConfig, get_curation_config
from src.config.project_context import (
    ProjectHasNoKeyError,
    ProjectNotBoundError,
    current_project_key,
)
from src.config.storage import allowed_source_roots, storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.repos import photo_reads
from src.db.session import project_tx
from src.domain.content_ref import ContentRef
from src.domain.derived_keys import cache_key_of_hex
from src.domain.storage_keys import STORE_ROOT, parse_key
from src.domain.wire_ids import WireIdError, to_uuid
from src.services.accounts import locked_access
from src.services.curation.derived_files import DerivedPhoto


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.photo_reads import CropSource, PhotoSource


# Use the structured logger when available; fall back to a structlog-
# compatible stdlib wrapper in slim test environments where the full
# ``src.core`` import chain (tritonclient, onnxruntime) isn't installed.
# Production always takes the first branch.
try:
    from src.core.logging import get_logger as _get_logger
except ImportError:
    try:
        import structlog as _structlog

        def _get_logger(name: str) -> Any:
            return _structlog.get_logger(name)
    except ImportError:
        import logging as _stdlib_logging

        class _KwargLogger:
            """Stdlib logger that swallows structlog-style kwargs."""

            def __init__(self, name: str) -> None:
                self._inner = _stdlib_logging.getLogger(name)

            def _format(self, msg: str, **kwargs: Any) -> str:
                if not kwargs:
                    return msg
                extras = ' '.join(f'{k}={v!r}' for k, v in kwargs.items())
                return f'{msg} {extras}'

            def debug(self, msg: str, **kwargs: Any) -> None:
                self._inner.debug(self._format(msg, **kwargs))

            def info(self, msg: str, **kwargs: Any) -> None:
                self._inner.info(self._format(msg, **kwargs))

            def warning(self, msg: str, **kwargs: Any) -> None:
                self._inner.warning(self._format(msg, **kwargs))

            def error(self, msg: str, **kwargs: Any) -> None:
                self._inner.error(self._format(msg, **kwargs))

        def _get_logger(name: str) -> Any:
            return _KwargLogger(name)


def get_logger(name: str) -> Any:
    """Module-local re-export so callers can patch this in tests."""
    return _get_logger(name)


logger = get_logger(__name__)


# =============================================================================
# Path Roots
# =============================================================================


def _bound_originals_dir() -> Path | None:
    """The kept originals of the bound project; ``None`` (fail closed) with no project bound,
    a project without a key, or a store that is not a local folder."""
    try:
        return originals_dir(current_project_key())
    except (ProjectNotBoundError, ProjectHasNoKeyError):
        return None


def _configured_roots(config: CurationConfig | None = None) -> tuple[Path, ...]:
    """Every root a photo of the bound project may be served from: the roots of
    :func:`~src.config.storage.allowed_source_roots` (the person's) plus the project's kept originals.

    Consulted by :func:`resolve_safe_path`'s absolute-path branch and by
    :func:`resolve_crop_root` — anything outside this list is rejected / unmatched. The folder
    a run walks is only ``allowed_source_roots``: a run is never pointed at the originals.
    """
    roots = allowed_source_roots(config or get_curation_config())
    kept = _bound_originals_dir()
    return roots if kept is None else (*roots, kept)


def is_servable_image_path(path: str) -> bool:
    """Whether the image server can later serve ``path`` as an item's
    ``image_path``: an absolute path under one of the configured source
    roots (:func:`_configured_roots`). Ingest refuses anything else so a
    stored item never points at an image no route can return."""
    if not path.startswith('/'):
        return False
    try:
        candidate = Path(path).resolve()
    except OSError:
        return False
    for root in _configured_roots():
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            continue
        return True
    return False


UNSERVABLE_PATH_ERROR = (
    'image path is not under a configured source root (OP_SOURCE_ROOT / '
    'OP_SOURCE_PATH_ALIASES), so its images could not be served'
)


# =============================================================================
# Path Resolution / Traversal Guard
# =============================================================================


def resolve_safe_path(
    rel_path: str,
    root: Path,
    *,
    allowed_roots: Sequence[Path] | None = None,
) -> Path:
    """Resolve a relative path under ``root`` and reject traversal attempts.

    Args:
        rel_path: Relative path under root. Forward or back slashes, but
            must NOT be absolute and must NOT contain ``..`` segments.
        root: Whitelisted root directory (must already be a real path).
        allowed_roots: Roots an *absolute* ``rel_path`` is permitted to
            resolve under. Defaults to the caller's configured
            ``CurationConfig`` roots (:func:`_configured_roots`).

    Returns:
        Absolute resolved path that is guaranteed to be within ``root``
        (relative input) or one of ``allowed_roots`` (absolute input).

    Raises:
        RequestRejectedError(400): If the path is absolute, contains traversal
            segments, or resolves outside the whitelisted roots.
        RequestRejectedError(404): If the resolved path does not exist.
    """
    if not rel_path:
        raise RequestRejectedError(status_code=400, detail='path is required')

    normalized = rel_path.replace('\\', '/')

    # Absolute paths are accepted only when they fall under one of the
    # whitelisted roots (the configured source_root + source_path_aliases).
    # This is the path shape used by callers that store full absolute
    # paths in the item document's ``image_path``.
    if normalized.startswith('/'):
        allowed = tuple(allowed_roots) if allowed_roots is not None else _configured_roots()
        try:
            abs_candidate = Path(normalized).resolve()
        except OSError as exc:  # malformed input
            raise RequestRejectedError(status_code=400, detail=f'invalid path: {exc}') from exc
        for whitelisted in allowed:
            try:
                abs_candidate.relative_to(whitelisted.resolve())
            except ValueError:
                continue
            if not abs_candidate.exists():
                raise RequestRejectedError(status_code=404, detail=f'image not found: {rel_path}')
            return abs_candidate
        logger.warning('path_traversal_absolute', path=rel_path)
        raise RequestRejectedError(status_code=400, detail='absolute paths not allowed')

    if normalized.startswith('~'):
        logger.warning('path_traversal_absolute', path=rel_path)
        raise RequestRejectedError(status_code=400, detail='absolute paths not allowed')

    parts = [p for p in normalized.split('/') if p not in ('', '.')]
    if any(p == '..' for p in parts):
        logger.warning('path_traversal_dotdot', path=rel_path)
        raise RequestRejectedError(status_code=400, detail='path traversal not allowed')

    # Resolve and confirm the result is still under root.
    root_resolved = root.resolve()
    candidate = (root_resolved / Path(*parts)).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        logger.warning(
            'path_traversal_escape', path=rel_path, resolved=str(candidate), root=str(root_resolved)
        )
        raise RequestRejectedError(status_code=400, detail='path escapes root') from exc

    if not candidate.exists():
        raise RequestRejectedError(status_code=404, detail=f'image not found: {rel_path}')

    return candidate


# =============================================================================
# The photo and the item's box, from the record
# =============================================================================


def derived_photo(source: PhotoSource) -> DerivedPhoto:
    """The photo as the derived-file readers take it: its key, its path and the content row.

    Raises:
        RequestRejectedError: 404 when the key names no reachable root on this host."""
    try:
        path = str(build_rooted_store(storage_root_paths()).local_path_for(source.storage_key))
    except NoLocalPathError:
        path = source.storage_key  # a bucket object has no path; its key names it
    except (ValueError, RootNotConfiguredError) as exc:
        raise RequestRejectedError(
            status_code=404, detail=f'image file not reachable: {source.image_id}'
        ) from exc
    content = (
        None
        if source.content_sha256 is None
        else ContentRef(
            size=source.size_bytes, imohash=source.imohash, sha256=source.content_sha256
        )
    )
    return DerivedPhoto(
        source.image_id,
        path,
        storage_key=source.storage_key,
        content=content,
        media_kind=source.media_kind,
        cache_key=cache_key_of_hex(source.content_sha256, source.imohash),
        locked=source.locked,
    )


def stored_original_key(photo: DerivedPhoto) -> str | None:
    """The ``store/...`` key of the photo's kept original, or ``None`` for a file read in place from a
    source folder (that one a route sends itself)."""
    key = photo.storage_key
    return key if key is not None and parse_key(key).root == STORE_ROOT else None


def stored_original_present(key: str) -> bool:
    """Whether the store holds the kept original ``key`` (blocking: a bucket asks the network; callers
    off the loop use a thread). A root with no store here is "not there"."""
    try:
        return build_rooted_store(storage_root_paths()).exists(key)
    except RootNotConfiguredError:
        return False


async def find_photo(session: AsyncSession, project_id: uuid.UUID, image_id: str) -> PhotoSource:
    """The bound project's photo ``image_id`` (404 for any other id, so a photo another project
    holds is not distinguishable from a missing one)."""
    try:
        wanted = to_uuid(image_id)
    except WireIdError as exc:
        raise RequestRejectedError(status_code=404, detail=f'image not found: {image_id}') from exc
    async with project_tx(session, project_id):
        found = await read_photo(session, project_id, wanted)
    if found is None:
        raise RequestRejectedError(status_code=404, detail=f'image not found: {image_id}')
    return found


async def read_photo(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID
) -> PhotoSource | None:
    """The photo read inside the caller's open transaction, through the locked-folder gate
    (:func:`may_read`): ``None`` for a missing photo and for a locked one this request may not read. For a
    caller that owns its transaction (a share's read-only one); everyone else uses :func:`find_photo`."""
    found = await photo_reads.photo_source(session, project_id, image_id)
    return found if found is not None and await may_read(found) else None


async def may_read(photo: PhotoSource) -> bool:
    """A photo in the locked folder is read only inside a session that unlocked it (a worker, a key and a
    locked session all find it missing, as a photo of another project is); a read moves the end of the
    elevation. Every file route and every service that opens a photo by its id passes through here."""
    if not photo.locked:
        return True
    if not locked_access.is_open():
        return False
    await locked_access.extend()
    return True


async def find_crop(session: AsyncSession, project_id: uuid.UUID, crop_id: str) -> CropSource:
    """The bound project's item ``crop_id`` with its photo and box (404 when there is none)."""
    try:
        wanted = to_uuid(crop_id)
    except WireIdError as exc:
        raise RequestRejectedError(status_code=404, detail=f'crop not found: {crop_id}') from exc
    async with project_tx(session, project_id):
        found = await photo_reads.crop_source(session, project_id, wanted)
    if found is None or not await may_read(found.photo):
        raise RequestRejectedError(status_code=404, detail=f'crop not found: {crop_id}')
    return found


async def find_region_box(
    session: AsyncSession, project_id: uuid.UUID, item_key: int, box_id: str
) -> tuple[float, float, float, float] | None:
    """The box ``box_id`` of the item, whatever its state; ``None`` when the item has none."""
    async with project_tx(session, project_id):
        return await photo_reads.region_bbox(session, item_key, box_id)


def resolve_crop_root(image_path: str, config: CurationConfig | None = None) -> Path:
    """Pick the right filesystem root for a stored ``image_path``.

    For absolute paths, the longest matching configured root wins (the
    primary ``source_root`` or a ``source_path_aliases`` entry). For
    relative paths, the leading path segment is matched (exact or as a
    prefix) against ``source_path_aliases`` keys; anything unmatched
    falls back to ``source_root``.
    """
    cfg = config or get_curation_config()
    normalized = image_path.replace('\\', '/')

    if normalized.startswith('/'):
        try:
            abs_candidate = Path(normalized).resolve()
        except OSError:
            return cfg.source_root
        # Pick the most specific (longest) matching root.
        best: Path | None = None
        for root in _configured_roots(cfg):
            try:
                abs_candidate.relative_to(root.resolve())
            except ValueError:
                continue
            if best is None or len(str(root)) > len(str(best)):
                best = root
        return best if best is not None else cfg.source_root

    head = normalized.lstrip('/').split('/', 1)[0].lower()
    for alias, alias_root in cfg.source_path_aliases.items():
        alias_lower = alias.lower()
        if head == alias_lower or head.startswith(alias_lower):
            return alias_root
    return cfg.source_root


SOURCE_MISSING = 'source_missing'
SOURCE_CHANGED = 'source_changed'


def source_root_name(root: Path, config: CurationConfig | None = None) -> str:
    """The operator-facing name of a configured root: its ``source_path_aliases``
    key, ``upload_root``, ``store`` (the bound project's kept originals) or ``source_root``. Names only; host paths stay out of
    the answer."""
    cfg = config or get_curation_config()
    for alias, alias_root in cfg.source_path_aliases.items():
        if alias_root == root:
            return alias
    if root == cfg.upload_root:
        return 'upload_root'
    if root == _bound_originals_dir():
        return 'store'
    return 'source_root'


def source_missing_detail(
    root: Path, rel_path: str, config: CurationConfig | None = None
) -> dict[str, Any]:
    """Typed 404 body for an image whose file is not reachable.

    ``root_mounted`` separates "the whole source root is gone (dataset moved,
    volume not mounted)" from "this one file is gone under a reachable root".
    """
    name = source_root_name(root, config)
    mounted = root.is_dir()
    if mounted:
        message = f'image file not found under source root {name!r}'
    else:
        message = (
            f'source root {name!r} is not mounted or reachable; '
            'mount the dataset again or point the root at its new location'
        )
    return {
        'error': SOURCE_MISSING,
        'alias': name,
        'root_mounted': mounted,
        'image_path': rel_path,
        'message': message,
    }


def source_missing_detail_for(image_path: str) -> dict[str, Any]:
    """:func:`source_missing_detail` for ``image_path`` under the root :func:`resolve_crop_root` picks."""
    return source_missing_detail(resolve_crop_root(image_path), image_path)


def source_changed_detail(image_path: str) -> dict[str, Any]:
    """Typed 409 body for an image whose original is not the file that was ingested."""
    return {
        'error': SOURCE_CHANGED,
        'image_path': image_path,
        'message': (
            'the image file changed on disk after it was ingested; '
            're-scan its source so the photo is read again'
        ),
    }
