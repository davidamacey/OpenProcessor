"""Storage keys: ``<root>/<part>/<part>...``, relative, ``/``-separated, never leaving the root.

Postgres rows store these keys, never absolute paths (02c section 5). Every key is built with
:func:`make_key` and read back with :func:`parse_key`; both refuse the shapes that could escape
a root or name an ambiguous path.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from src.domain import derived_keys


ROOT_NAMES = frozenset(
    {'source', 'projects', 'models', 'staging', 'upgrade', 'bakeoff_results', 'store', 'incoming'}
)

# The Rust store names a kept original ``projects/<key>/originals/...``; Python reads it under its
# read-only root ``store``.
STORE_ROOT = 'store'
# Direct uploads waiting to be ingested (``incoming/<slug>/...``); exists only with a bucket.
INCOMING_ROOT = 'incoming'
_STORE_PREFIX = f'{STORE_ROOT}/'
_RUST_STORE_AREA = 'projects/'
_ORIGINAL_KEY = re.compile(
    r'store/projects/(?P<project>\d+)/originals/[0-9a-f]{2}/(?P<sha>[0-9a-f]{64})'
)


QUARANTINE_DIR = '.op-quarantine'
"""The hidden folder at the top of a source root that holds the originals quarantine moved aside
(``source/<root name>/.op-quarantine/<project slug>/<path>``); the walkers and the scans skip it, and
the front's ``quarantine_files`` call (``engine/crates/op_api/src/photo_path/quarantine.rs``) names it too."""
PROJECT_STATE_ROOT_NAME = 'project_state'
"""The root name of the project's own folder (dataset-import copies and uploads): never quarantined."""


class ParsedKey(NamedTuple):
    root: str
    parts: tuple[str, ...]


def _check_part(part: str) -> str:
    if not part or part in {'.', '..'} or '/' in part or '\\' in part or '\x00' in part:
        raise ValueError(f'unsafe storage key part: {part!r}')
    return part


def _check_root(root: str) -> str:
    if root not in ROOT_NAMES:
        raise ValueError(f'unknown storage root: {root!r}')
    return root


def make_key(root: str, *parts: str) -> str:
    """Join a root name and path parts into a key; each part is one path segment."""
    return '/'.join([_check_root(root), *(_check_part(p) for p in parts)])


def parse_key(key: str) -> ParsedKey:
    """Split a key into its root and parts, refusing anything :func:`make_key` would refuse."""
    root, *parts = key.split('/')
    return ParsedKey(_check_root(root), tuple(_check_part(p) for p in parts))


def crop_key(project_key: int, image_id: str, name: str) -> str:
    """The key of a crop file in the store: ``store/projects/<key>/derived/crops/<image id>/<name>``.

    ``name`` is ``<box id>_<variant>.jpg`` (:func:`src.domain.derived_keys.crop_name`); the same
    layout the engine writes (``derived_key_cases.json``).
    """
    if not derived_keys.CROP_NAME.fullmatch(name):
        raise ValueError(f'unsafe storage key part: crop name {name!r}')
    return make_key(
        STORE_ROOT,
        *derived_keys.derived_dir(project_key).split('/'),
        derived_keys.CROPS,
        derived_keys.check_image_id(image_id),
        name,
    )


def raw_preview_key(project_key: int, sha256: str) -> str:
    """The key of a camera RAW's embedded JPEG in the store:
    ``store/projects/<key>/derived/raw_previews/<sha256[0:2]>/<sha256>.jpg``. The front writes it
    (``raw_preview`` call); Python reads it."""
    return make_key(
        STORE_ROOT,
        *derived_keys.derived_dir(project_key).split('/'),
        *derived_keys.raw_preview_path(sha256).split('/'),
    )


def motion_clip_key(project_key: int, image_id: str) -> str:
    """The key of the clip the front takes out of an Android motion photo:
    ``store/projects/<key>/derived/thumbs/<image id>/motion.mp4`` (``engine/crates/op_api/src/photo_path/motion_photo.rs``
    keeps it there). An Apple Live Photo's clip is a member file of its own, never under this name."""
    return make_key(
        STORE_ROOT,
        *derived_keys.derived_dir(project_key).split('/'),
        derived_keys.THUMBS,
        derived_keys.check_image_id(image_id),
        'motion.mp4',
    )


# The kinds of derived file Python may write and delete in the store (the engine's ``DerivedKind``
# names ``exports``, ``training``, ``snapshots`` and ``video`` in ``engine/crates/op_storage/src/keys.rs``).
STORE_WRITABLE_KINDS = frozenset({'exports', 'training', 'snapshots', 'video'})


def store_kind_key(project_key: str, kind: str, *parts: str) -> str:
    """``store/projects/<key>/derived/<kind>/<part>...``: a key in one of the writable kinds."""
    if kind not in STORE_WRITABLE_KINDS:
        raise ValueError(f'not a writable store kind: {kind!r}')
    return make_key(
        STORE_ROOT,
        *derived_keys.derived_dir(int(project_key)).split('/'),
        kind,
        *parts,
    )


def is_store_writable(parts: tuple[str, ...]) -> bool:
    """Whether ``parts`` (a ``store`` key without its root) is ``projects/<key>/derived/<kind>/<name>...``
    with a writable kind and at least one part after it."""
    return (
        len(parts) >= 5
        and parts[0] == 'projects'
        and parts[1].isdecimal()
        and parts[2] == 'derived'
        and parts[3] in STORE_WRITABLE_KINDS
    )


def rust_key(key: str) -> str:
    """The key as the Rust services name it: the ``store/`` root name is dropped, any other key is kept."""
    return key.removeprefix(_STORE_PREFIX)


def python_key(key: str) -> str:
    """The key as Python records it: a ``projects/...`` key of the Rust store gets ``store/`` in front."""
    return f'{_STORE_PREFIX}{key}' if key.startswith(_RUST_STORE_AREA) else key


def original_sha(key: str, project_key: int) -> str | None:
    """The SHA-256 (hex) of a kept original of ``project_key``
    (``store/projects/<project key>/originals/<xx>/<sha256>``); ``None`` for any other key."""
    match = _ORIGINAL_KEY.fullmatch(key)
    if match is None or int(match['project']) != project_key:
        return None
    return match['sha']


def is_quarantinable(key: str) -> bool:
    """Whether ``key`` names a file read in place from a source folder that quarantine may move:
    ``source/<root name>/<path>`` with a path, under a root other than the project's own folder and
    not already inside the quarantine folder."""
    try:
        parsed = parse_key(key)
    except ValueError:
        return False
    return (
        parsed.root == 'source'
        and len(parsed.parts) >= 2
        and parsed.parts[0] != PROJECT_STATE_ROOT_NAME
        and parsed.parts[1] != QUARANTINE_DIR
    )


def quarantine_key(source_key: str, project_slug: str) -> str:
    """Where quarantine puts ``source_key``: ``source/<root>/.op-quarantine/<project slug>/<path>``, in
    the same source root (so the move is one rename). Raises ``ValueError`` for a key quarantine does
    not move (:func:`is_quarantinable`) or an unsafe slug."""
    if not is_quarantinable(source_key):
        raise ValueError(f'not a key quarantine moves: {source_key!r}')
    root, *rest = parse_key(source_key).parts
    return make_key('source', root, QUARANTINE_DIR, project_slug, *rest)
