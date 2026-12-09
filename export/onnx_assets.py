"""Fetch one file of the published ONNX asset set (``scripts/release/publish_onnx_assets.py``).

The source is the first of: the ``source`` argument, ``OP_ONNX_ASSET_SOURCE``, the release URL of this
version. It is a folder (an absolute path or a relative one), a ``file://`` URL of a folder, or an
``https://`` base URL; any other scheme is refused, and so is a plain ``http://`` URL. The release URL is
the one a published release has. An install resolves the source in this order: ``OP_ONNX_ASSET_SOURCE`` set
by the user (shell or ``.env``), then the ``onnx_assets/`` folder of the release bundle
(``scripts/release/build_deploy_bundle.sh`` ships it; the installer passes ``/app/onnx_assets``), then the
release URL.

Every file is checked against the SHA-256 its caller pins, so a source can be a plain mirror: a file that
differs is never kept.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from urllib.parse import unquote, urlparse

import requests


SOURCE_ENV = 'OP_ONNX_ASSET_SOURCE'
GITHUB_REPO = 'davidamacey/OpenProcessor'
DOWNLOAD_TIMEOUT_S = 120
BLOCK = 1 << 20
_VERSION_FILE = Path(__file__).resolve().parent.parent / 'VERSION'


class AssetError(RuntimeError):
    """The asset cannot be used: not the pinned file, or a source that is not allowed."""


class AssetUnavailableError(AssetError):
    """No source has the file (missing from the folder, or the release URL does not answer): not a
    fault of the install, and the caller can carry on without the model."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(BLOCK), b''):
            digest.update(block)
    return digest.hexdigest()


def release_url() -> str:
    """The folder a published release of this version serves its assets from."""
    version = _VERSION_FILE.read_text(encoding='utf-8').strip()
    return f'https://github.com/{GITHUB_REPO}/releases/download/v{version}'


def resolve_source(source: str | None = None) -> str:
    """``source``, else ``OP_ONNX_ASSET_SOURCE``, else the release URL of this version."""
    return source or os.environ.get(SOURCE_ENV) or release_url()


def fetch(file: str, dest: Path, sha256: str, *, source: str | None = None) -> Path:
    """Put the asset ``file`` at ``dest`` and return it; a ``dest`` that already has the pinned digest is kept.

    Raises:
        AssetUnavailableError: the file is not at the source, or the release URL cannot be reached.
        AssetError: the source scheme is not allowed, or the file's SHA-256 is not ``sha256`` (the
            file is not kept).
    """
    if dest.is_file() and sha256_of(dest) == sha256:
        return dest
    base = resolve_source(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + '.part')
    try:
        _copy(base, file, partial)
        got = sha256_of(partial)
        if got != sha256:
            raise AssetError(f'{file} from {base}: SHA-256 {got} is not the pinned {sha256}')
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    return dest


def fetch_index(file: str, dest: Path, *, source: str | None = None) -> Path:
    """Put the set's own index file (``manifest.json``) at ``dest``. It carries no pin of its own: it is
    what names the SHA-256 of every other file, so a caller trusts the source it came from (a release
    bundle verified against its SHA256SUMS, or the release URL over https).

    Raises:
        AssetUnavailableError: the file is not at the source, or the release URL cannot be reached.
        AssetError: the source scheme is not allowed.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    _copy(resolve_source(source), file, dest)
    return dest


def _copy(base: str, file: str, partial: Path) -> None:
    parsed = urlparse(base)
    if parsed.scheme == 'https':
        url = f'{base.rstrip("/")}/{file}'
        try:
            with (
                requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_S) as r,
                partial.open('wb') as out,
            ):
                r.raise_for_status()
                for block in r.iter_content(BLOCK):
                    out.write(block)
        except requests.RequestException as exc:
            raise AssetUnavailableError(
                f'cannot download {url} ({exc}); if no release carries the ONNX assets yet, set '
                f'{SOURCE_ENV} to a folder built with scripts/release/publish_onnx_assets.py'
            ) from exc
        return
    if parsed.scheme == 'file':
        folder = Path(unquote(parsed.path))
    elif parsed.scheme == '':
        folder = Path(base)
    else:
        raise AssetError(f'{base}: use a folder, a file:// URL or an https:// URL')
    path = folder / file
    if not path.is_file():
        raise AssetUnavailableError(f'{path}: no such asset file')
    with path.open('rb') as src, partial.open('wb') as out:
        shutil.copyfileobj(src, out, BLOCK)
