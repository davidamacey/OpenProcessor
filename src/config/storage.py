"""Physical directories of the named storage roots (02c section 5), from the existing settings.

No new variable: each root reads where today's code reads it. The ``projects`` root holds
``<slug>/...`` under ``OP_PROJECTS_DATA_ROOT``; the ``staging`` root holds the client images a queued VLM batch reads (``<state>/staging``);
``upgrade`` lives under ``OP_STATE_DIR``. ``bakeoff_results`` is the per-project
bake-off results directory where it already is (``<state>/projects/<slug>/bakeoff_jobs/out``): key
``bakeoff_results/<slug>/<job_id>``. Uploaded models keep the key ``models/pytorch_models/<file>``;
that sub-folder is the separate ``pytorch_models`` mount, not a folder of the models root.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from src.config.curation_accessors import get_curation_config
from src.config.env import EnvError, env_bool, env_optional_str, env_path, env_str
from src.config.projects import projects_data_root


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from src.config.curation import CurationConfig


PYTORCH_MODELS_DIR = Path('/app/pytorch_models')
# The name the key of a photo under ``cfg.source_root`` carries, and the one for the project folders
# of the state directory (dataset copies): ``source/<name>/<relative path>``.
SOURCE_ROOT_NAME = 'source_root'
PROJECT_STATE_ROOT = 'project_state'
STORAGE_URL_VAR = 'OP_STORAGE_URL'
S3_ENDPOINT_VAR = 'OP_STORAGE_S3_ENDPOINT'
S3_ALLOW_HTTP_VAR = 'OP_STORAGE_S3_ALLOW_HTTP'
S3_REGION_VAR = 'OP_STORAGE_S3_REGION'
S3_ACCESS_KEY_ID_FILE_VAR = 'OP_STORAGE_S3_ACCESS_KEY_ID_FILE'
S3_ACCESS_KEY_VALUE_FILE_VAR = 'OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE'
SCRATCH_ROOT_VAR = 'OP_STORAGE_SCRATCH_ROOT'
DEFAULT_S3_REGION = 'us-east-1'


def s3_region() -> str:
    """The bucket's region, by the same rule as the Rust front (``op_storage``): the setting, else the
    standard ``AWS_REGION`` / ``AWS_DEFAULT_REGION``, else ``us-east-1``. Both sides must sign for the
    same region."""
    for name in (S3_REGION_VAR, 'AWS_REGION', 'AWS_DEFAULT_REGION'):
        value = env_str(name)
        if value:
            return value
    return DEFAULT_S3_REGION


@dataclass(frozen=True)
class StorageRootPaths:
    # Root name to folder: the ``source/<root name>/...`` keys of photos read in place.
    source_roots: Mapping[str, Path]
    projects: Path
    models: Path
    staging: Path
    upgrade: Path
    bakeoff_results: Path
    pytorch_models: Path
    # The directory of the Rust durable store (``OP_STORAGE_URL``), None when it has none.
    store: Path | None = None
    # The bucket of an ``s3://`` store, None with a local store: the ``store`` and ``incoming`` roots.
    s3: S3StoreSettings | None = None


@dataclass(frozen=True)
class S3StoreSettings:
    bucket: str
    endpoint_url: str | None
    region: str
    # Both set (read from files), or both None: boto3's default credential chain.
    access_key_id: str | None = field(repr=False)
    secret_access_key: str | None = field(repr=False)
    scratch_root: Path


def storage_root_paths() -> StorageRootPaths:
    cfg = get_curation_config()
    return StorageRootPaths(
        source_roots=source_root_folders(cfg),
        projects=projects_data_root(),
        models=env_path('OP_TRITON_MODEL_REPO', '/app/models'),
        staging=staging_dir(cfg),
        upgrade=cfg.state_dir / 'upgrade',
        bakeoff_results=cfg.state_dir / 'projects',
        pytorch_models=PYTORCH_MODELS_DIR,
        store=store_local_dir(),
        s3=store_s3_settings() if store_is_bucket() else None,
    )


def source_root_folders(cfg: CurationConfig) -> dict[str, Path]:
    """Root name to folder for the ``source`` keys: each ``source_path_aliases`` name, ``source_root``
    and ``project_state`` (``<state dir>/projects``, where dataset copies live)."""
    return {
        **cfg.source_path_aliases,
        SOURCE_ROOT_NAME: cfg.source_root,
        PROJECT_STATE_ROOT: cfg.state_dir / 'projects',
    }


def staging_dir(cfg: CurationConfig) -> Path:
    """Where the images of queued VLM batches wait for their job: one directory for the deployment."""
    return cfg.state_dir / 'staging'


def store_local_dir() -> Path | None:
    """The directory of a ``file://`` ``OP_STORAGE_URL``; ``None`` when it is unset or an ``s3://`` URL.

    Raises :class:`EnvError` naming the variable for any other value, as the Rust side refuses it.
    """
    url = env_optional_str(STORAGE_URL_VAR)
    if url is None or url.startswith('s3://'):
        return None
    if not url.startswith('file://'):
        raise EnvError(STORAGE_URL_VAR, url, 'expected file:///absolute/dir or s3://bucket')
    directory = url.removeprefix('file://')
    if not directory.startswith('/'):
        raise EnvError(STORAGE_URL_VAR, url, 'a file:// URL needs an absolute path')
    return Path(directory)


def store_is_bucket() -> bool:
    """Whether ``OP_STORAGE_URL`` names a bucket (``s3://...``): the one place that decides."""
    url = env_optional_str(STORAGE_URL_VAR)
    return url is not None and url.startswith('s3://')


def scratch_root() -> Path:
    """The local folder where files for tools (ffmpeg) and transfers live while the store is a bucket.

    Raises :class:`EnvError` naming ``OP_STORAGE_SCRATCH_ROOT`` when it is unset or not absolute.
    """
    value = env_optional_str(SCRATCH_ROOT_VAR)
    if value is None:
        raise EnvError(SCRATCH_ROOT_VAR, '', 'not set: a bucket store needs a local scratch folder')
    if not value.startswith('/'):
        raise EnvError(SCRATCH_ROOT_VAR, value, 'must be an absolute folder')
    return Path(value)


def scratch_exports_dir(project_key: int) -> Path:
    """Where a project's export is built while the store is a bucket: ``<scratch root>/projects/
    <project key>/exports``. A building place only; the finished export lives in the bucket."""
    return scratch_root() / 'projects' / str(project_key) / 'exports'


def store_bucket() -> str | None:
    """The bucket of an ``s3://`` ``OP_STORAGE_URL``; ``None`` with a local or unset store.

    Raises :class:`EnvError` naming the variable for an ``s3://`` URL that is not ``s3://<bucket>``.
    """
    if not store_is_bucket():
        return None
    url = env_optional_str(STORAGE_URL_VAR) or ''
    bucket = url.removeprefix('s3://')
    if not bucket or '/' in bucket:
        raise EnvError(STORAGE_URL_VAR, url, 'expected s3://bucket with no path')
    return bucket


def store_s3_settings() -> S3StoreSettings:
    """The settings of a bucket ``store`` root, read from the variables the Rust side also reads.

    Raises :class:`EnvError` naming the variable for a URL that is not ``s3://<bucket>``, an
    ``http://`` endpoint without ``OP_STORAGE_S3_ALLOW_HTTP``, a half or unreadable credential
    pair, or a missing scratch root. A credential value is never part of an error.
    """
    bucket = store_bucket()
    if bucket is None:
        url = env_optional_str(STORAGE_URL_VAR) or ''
        raise EnvError(STORAGE_URL_VAR, url, 'expected s3://bucket with no path')
    endpoint = env_optional_str(S3_ENDPOINT_VAR)
    if endpoint is not None and endpoint.startswith('http://') and not env_bool(S3_ALLOW_HTTP_VAR):
        raise EnvError(
            S3_ENDPOINT_VAR,
            endpoint,
            f'plain http needs {S3_ALLOW_HTTP_VAR}=true (local test servers)',
        )
    key_id = _credential(S3_ACCESS_KEY_ID_FILE_VAR, S3_ACCESS_KEY_VALUE_FILE_VAR)
    secret = _credential(S3_ACCESS_KEY_VALUE_FILE_VAR, S3_ACCESS_KEY_ID_FILE_VAR)
    if (key_id is None) != (secret is None):
        empty = S3_ACCESS_KEY_ID_FILE_VAR if key_id is None else S3_ACCESS_KEY_VALUE_FILE_VAR
        other = S3_ACCESS_KEY_VALUE_FILE_VAR if key_id is None else S3_ACCESS_KEY_ID_FILE_VAR
        raise EnvError(
            empty,
            env_optional_str(empty) or '',
            f'the file is empty while {other} holds a value: both or neither',
        )
    return S3StoreSettings(
        bucket=bucket,
        endpoint_url=endpoint,
        region=s3_region(),
        access_key_id=key_id,
        secret_access_key=secret,
        scratch_root=scratch_root(),
    )


def _credential(file_var: str, other_file_var: str) -> str | None:
    """The content of the file ``file_var`` names; ``None`` when both variables are unset or empty, or
    when the file is empty (two empty files mean the standard AWS chain, as the Rust store reads them;
    the caller refuses an empty file beside a filled one)."""
    path = env_optional_str(file_var)
    if path is None:
        if env_optional_str(other_file_var) is not None:
            raise EnvError(file_var, '', f'not set: it goes with {other_file_var}, both or neither')
        return None
    try:
        text = Path(path).read_text(encoding='utf-8').strip()
    except OSError as exc:
        raise EnvError(file_var, path, f'the file cannot be read ({type(exc).__name__})') from exc
    return text or None


def require_storage_url() -> None:
    """Stop a process that reads kept photos when ``OP_STORAGE_URL`` is missing or malformed.

    :func:`store_local_dir` answers ``None`` for an unset variable (a process that never touches the
    store may run without it); a process that does must name it at its start.
    """
    if env_optional_str(STORAGE_URL_VAR) is None:
        raise EnvError(STORAGE_URL_VAR, '', 'not set: file:///absolute/dir or s3://bucket')
    store_local_dir()


def configured_source_roots(config: CurationConfig | None = None) -> tuple[Path, ...]:
    """Every root a photo's path may sit under: ``source_root``, ``upload_root`` and each
    ``source_path_aliases`` value. The upload root is server-managed, so an uploaded photo's stored
    path passes the same guard as a mounted source folder."""
    cfg = config or get_curation_config()
    return (cfg.source_root, cfg.upload_root, *cfg.source_path_aliases.values())


_GRANTED_ROOTS: contextvars.ContextVar[frozenset[str] | None] = contextvars.ContextVar(
    'op_granted_source_roots', default=None
)
"""The root names the request's person may read (``None``: no limit, as for an admin, a script, a worker)."""


def grantable_source_roots(config: CurationConfig | None = None) -> dict[str, Path]:
    """Root name to folder for the roots an admin may grant a person: ``source_root`` under its name and
    each ``source_path_aliases`` entry. The upload root is every person's own and is not granted."""
    cfg = config or get_curation_config()
    return {SOURCE_ROOT_NAME: cfg.source_root, **cfg.source_path_aliases}


def limit_source_roots(names: Collection[str] | None) -> None:
    """Limit the rest of this request to the granted root names (``None`` lifts the limit). Called by the
    project binding for a person who is not an admin; a context variable, so it follows the request's
    task and no other."""
    _GRANTED_ROOTS.set(None if names is None else frozenset(names))


def allowed_source_roots(config: CurationConfig | None = None) -> tuple[Path, ...]:
    """The roots the request's person may read: every configured root for an admin, a script or a worker,
    and for another person their upload root and the roots an admin granted them (``user_source_roots``).
    A granted name the install no longer configures grants nothing."""
    cfg = config or get_curation_config()
    granted = _GRANTED_ROOTS.get()
    if granted is None:
        return configured_source_roots(cfg)
    folders = grantable_source_roots(cfg)
    return (cfg.upload_root, *(folders[name] for name in sorted(granted) if name in folders))
