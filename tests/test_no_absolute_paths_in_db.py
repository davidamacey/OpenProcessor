"""Ratchet: Postgres rows store storage keys built by ``make_key``, never absolute paths.

An AST scan of ``src/db/repos/`` for any assignment (attribute, name, annotated name or keyword
argument such as ``values(x_storage_key=...)``) to a name ending in ``_storage_key``, ``_prefix``
or ``_key`` whose value is not a call to ``make_key`` or ``crop_key`` (``None`` clears a column and
is allowed). Names in :data:`NOT_STORAGE_KEYS` are other kinds of key (lock, idempotency, ...); add
a name there only when its column holds no storage path. The directory does not exist until the
repository lanes create it: a missing or empty directory passes.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from _scan import sources, text


REPOS_DIR = Path(__file__).resolve().parents[1] / 'src' / 'db' / 'repos'
SUFFIXES = ('_storage_key', '_prefix', '_key')
KEY_BUILDERS = frozenset({'make_key', 'crop_key'})
NOT_STORAGE_KEYS = frozenset(
    {
        'name_key',
        'space_key',
        'lock_key',
        'idempotency_key',
        'dedupe_key',
        'item_key',
        # integer join keys of a photo and a box row, never a path
        'photo_key',
        'box_key',
        # item and box keys again: a search's excluded subject and the by-key map of a box read
        'excluded_key',
        'by_key',
        'model_key',
        'source_key',
        # a served model-name prefix (``alpha__``), never a path
        'model_prefix',
        # the compared datasets' ids joined by commas, never a path
        'eval_dataset_key',
        # integer keys of a video, a track, an entity and its parent (claim, track and entity rows)
        'video_key',
        'track_key',
        'entity_key',
        'parent_key',
        # the keyset cursor's integer photo key in a raw statement's bind parameters
        'after_key',
        # the integer photo key a duplicate group's ranking chose as its best pick
        'auto_top_key',
        # integer keys of a calendar account and of the person entity a birthday entry links to
        'account_key',
        'person_entity_key',
        # integer keys of a print document and of the person or event entity it is made from
        'print_key',
        'source_entity_key',
        # chapter 13 and 16 rows: the integer keys of a person, a session, an API key and a phone, and a
        # passkey's public key (INTERFACE sections 3 and 4); none holds a path
        'user_key',
        'created_by_user_key',
        # the integer key of the person who activated a config revision (``config_activations``)
        'activated_by_user_key',
        'actor_user_key',
        'subject_user_key',
        'session_key',
        'key_key',
        'device_key',
        'public_key',
        # chapter 15 rows: the integer keys of an album's entity, a share, a link, the people and group
        # a share is made to or for (``src/db/models/sharing.py``, ``user_groups``); none holds a path
        # the seeded hash that orders an assist-loop review sample (``assist_loop_record.py``); not a path
        'sort_key',
        'album_entity_key',
        'share_key',
        'link_key',
        'grantee_user_key',
        'grantee_group_key',
        'owner_user_key',
        'partner_user_key',
        # the twelve hex digits of a photo's content hash a picture url carries (``c=``), set on a
        # record, never written to a column
        'cache_key',
        # a holiday's plate text (``holiday:<country>[-<subdivision>]:<name>``), never a path
        'holiday_key',
    }
)


def _target_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _builds_key(value: ast.expr | None) -> bool:
    if isinstance(value, ast.Constant) and value.value is None:
        return True
    if isinstance(value, ast.Call):
        return _target_name(value.func) in KEY_BUILDERS
    if isinstance(value, ast.IfExp):
        return _builds_key(value.body) and _builds_key(value.orelse)
    return False


def _is_key_column(name: str | None) -> bool:
    return name is not None and name not in NOT_STORAGE_KEYS and name.endswith(SUFFIXES)


def find_violations(source: str, filename: str) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(source, filename=filename)):
        pairs: list[tuple[str | None, ast.expr | None]] = []
        lineno = getattr(node, 'lineno', 0)
        if isinstance(node, ast.Assign):
            pairs = [(_target_name(t), node.value) for t in node.targets]
        elif isinstance(node, ast.AnnAssign):
            # ``name: type`` with no value declares a field and assigns nothing
            pairs = [(_target_name(node.target), node.value)] if node.value is not None else []
        elif isinstance(node, ast.Call):
            pairs = [(kw.arg, kw.value) for kw in node.keywords]
        found.extend(
            f'{filename}:{lineno}: {name} is not built by make_key'
            for name, value in pairs
            if _is_key_column(name) and not _builds_key(value)
        )
    return found


def scan_directory(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    out: list[str] = []
    for path in sources(directory):
        if '_key' in text(path) or '_prefix' in text(
            path
        ):  # a column name carries a suffix of SUFFIXES
            out.extend(find_violations(text(path), str(path)))
    return out


def test_repos_write_keys_only_through_make_key() -> None:
    assert scan_directory(REPOS_DIR) == []


def test_missing_directory_passes(tmp_path: Path) -> None:
    assert scan_directory(tmp_path / 'absent') == []


@pytest.mark.parametrize(
    'line',
    [
        "row.artifact_storage_key = '/abs/path/model.pt'",
        'row.artifact_storage_key = path_arg',
        'stmt = insert(T).values(snapshot_storage_key=f"/data/{x}")',
        "cache_prefix = '/dev/shm/x'",
        'row.results_key: str = str(path)',
        "row.artifact_storage_key = make_key('projects', a) if a else path_arg",
    ],
)
def test_planted_violation_fails(tmp_path: Path, line: str) -> None:
    (tmp_path / 'bad.py').write_text(line + '\n', encoding='utf-8')
    assert len(scan_directory(tmp_path)) == 1


@pytest.mark.parametrize(
    'line',
    [
        "row.artifact_storage_key = make_key('projects', slug, 'training')",
        'row.crop_key = keys.crop_key(slug, item, box, 0)',
        'row.artifact_storage_key = None',
        'row.artifact_storage_key = make_key(*k.split("/")) if k is not None else None',
        'artifact_storage_key: str | None',
        'row.idempotency_key = request_id',
        'stmt = insert(T).values(lock_key=k, name=n)',
        'stmt = insert(T).values(video_key=k, track_key=t)',
        'params.update(after_at=a[0], after_key=a[1])',
    ],
)
def test_builders_none_and_other_keys_pass(tmp_path: Path, line: str) -> None:
    (tmp_path / 'ok.py').write_text(line + '\n', encoding='utf-8')
    assert scan_directory(tmp_path) == []
