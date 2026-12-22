#!/usr/bin/env python3
"""Move the local file store into a bucket: copy, verify every file, then hand over the switch.

Runs through ``./openprocessor storage move`` (the shell half stops the writers first and applies the
switch after); the folder that moves is the ``file://`` store of this process (``OP_STORAGE_URL``).

    python -m scripts.storage.move --to s3://bucket [--endpoint URL] --dry-run   # counts, writes nothing
    python -m scripts.storage.move --to s3://bucket                              # counts, then refuses
    python -m scripts.storage.move --to s3://bucket --yes                        # copy, verify, switch

The steps, each failing closed:

1. refuse unless the store is a local folder, the bucket never had versioning, the folder holds files and
   the bucket is this install's: empty, holding only keys of the folder (a move that was cut short before
   it wrote its marker), or carrying the marker object ``MARKER_KEY`` that an earlier run of this move
   wrote with this install's id. A bucket that holds any other object, a marker of another install, or
   whose listing cannot be read is refused: two installs sharing a prefix would delete each other's
   files on an erase;
2. list the files under the folder (count and bytes), without the readable tree (``readable/``): its
   files are hard links to originals that are listed under their own key, a bucket has no links, and a
   copy would be a second file of a photo that erasing it never reaches;
3. copy each file to the bucket key equal to its relative path through ``S3Store`` (boto3's managed
   upload; the file's SHA-256 is stored as the object's metadata). An object already there is skipped
   only when its size and recorded SHA-256 match the file; any other object there stops the move and
   nothing is overwritten. A re-run resumes from what is there;
4. read every object back and compare its SHA-256 with the file's. S3's own checksums are not enough:
   the checksum of a multipart object is a composite of its parts, not the hash of the file
   (https://docs.aws.amazon.com/AmazonS3/latest/userguide/checking-object-integrity-upload.html);
5. only after a clean verify, call the switch (``switch_install``: the ``.env`` writer, then the
   installer-state writer; a failing second writer puts the first one back).

Exit codes: 0 done (or dry run), 1 a step failed (the install stays on its local store), 2 refused.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import BotoCoreError, ClientError

from src.clients.s3_client import ObjectStoreError
from src.clients.storage.s3 import BucketVersioningError, S3Store, run_bounded, s3_store
from src.config.env import EnvError
from src.config.storage import (
    S3_ALLOW_HTTP_VAR,
    S3_ENDPOINT_VAR,
    S3_REGION_VAR,
    STORAGE_URL_VAR,
    S3StoreSettings,
    s3_region,
    store_is_bucket,
    store_local_dir,
)
from src.services.backup.sources import READABLE_FOLDER
from src.utils.http_download import sha256_file, sha256_stream


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

# The object the move writes before its first copy: ``{"install_id": ...}``, an id that is not a secret.
# It is not a store key (the store's keys start ``projects/``, ``incoming/`` and so on), so it never
# collides with a file of the folder and is never listed in the inventory.
MARKER_KEY = '.openprocessor/install.json'
# The user metadata name of an object's SHA-256 (S3 stores and returns it lower case).
SHA256_METADATA = 'sha256'


class MoveError(RuntimeError):
    """A step failed: the install stays on its local store."""


class MoveRefusedError(MoveError):
    """The move was not started: a precondition does not hold."""


class ConflictError(MoveError):
    """An object is already in the bucket at a key of the store and is not the file; nothing was overwritten."""


class VerifyError(MoveError):
    """An object read back from the bucket is not the file."""


@dataclass(frozen=True)
class LocalFile:
    key: str
    path: Path
    size: int


@dataclass(frozen=True)
class Inventory:
    files: tuple[LocalFile, ...]
    # Relative paths left out: a symlink (the store holds none of its own making; a folder link such as
    # ``current`` points at files that are listed under their real path), the half-written files of
    # a writer that was stopped mid-write (the Rust store's ``name#suffix`` files, ``.name.*.tmp`` files)
    # and the files of the readable tree (step 2).
    skipped: tuple[str, ...]

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)


@dataclass(frozen=True)
class MoveResult:
    files: int
    total_bytes: int
    skipped: int
    copied: int
    already_there: int
    verified: int
    switched: bool


def _is_leftover(name: str) -> bool:
    return '#' in name or (name.startswith('.') and name.endswith('.tmp'))


def inventory(root: Path) -> Inventory:
    """Every regular file under ``root`` with its key (the path relative to ``root``, ``/`` separated)."""
    files: list[LocalFile] = []
    skipped: list[str] = []
    for folder, dirs, names in os.walk(root, followlinks=False):
        base = Path(folder)
        dirs.sort()
        for name in sorted(names):
            path = base / name
            key = path.relative_to(root).as_posix()
            if path.is_symlink() or _is_leftover(name) or key.startswith(f'{READABLE_FOLDER}/'):
                skipped.append(key)
            else:
                files.append(LocalFile(key=key, path=path, size=path.stat().st_size))
        skipped.extend(
            (base / d).relative_to(root).as_posix() for d in dirs if (base / d).is_symlink()
        )
    return Inventory(files=tuple(files), skipped=tuple(sorted(skipped)))


def _copy_one(store: S3Store, item: LocalFile, copied: list[str], present: list[str]) -> None:
    digest = sha256_file(item.path)
    try:
        head = store.head(item.key)
    except FileNotFoundError:
        store.put_file(item.path, item.key, {SHA256_METADATA: digest})
        copied.append(item.key)
        return
    if head.size == item.size and head.metadata.get(SHA256_METADATA) == digest:
        present.append(item.key)
        return
    msg = (
        f'the bucket already holds a different object at {item.key!r} (size {head.size}, the file '
        f'{item.size}; recorded SHA-256 {head.metadata.get(SHA256_METADATA, "none")}, the file '
        f'{digest}): nothing was overwritten; remove or rename that object, then run the move again'
    )
    raise ConflictError(msg)


def copy_files(store: S3Store, files: tuple[LocalFile, ...]) -> tuple[int, int]:
    """Copy every file (at most ``TREE_WORKERS`` at once); returns ``(copied, already there)``.

    The first conflict or failed transfer stops the transfers not yet started and is raised.
    """
    copied: list[str] = []
    present: list[str] = []
    run_bounded(partial(_copy_one, store, item, copied, present) for item in files)
    return len(copied), len(present)


def _verify_one(store: S3Store, item: LocalFile, verified: list[str]) -> None:
    expected = sha256_file(item.path)
    try:
        head = store.head(item.key)
        if head.size != item.size:
            msg = f'{item.key!r} is {head.size} bytes in the bucket and {item.size} in the folder'
            raise VerifyError(msg)
        with store.open_read(item.key) as body:
            got = sha256_stream(body)
    except FileNotFoundError as exc:
        raise VerifyError(f'{item.key!r} is not in the bucket') from exc
    if got != expected:
        msg = f'{item.key!r} read back from the bucket has SHA-256 {got}, the file has {expected}'
        raise VerifyError(msg)
    verified.append(item.key)


def verify_files(store: S3Store, files: tuple[LocalFile, ...]) -> int:
    """Read every object back and compare its SHA-256 with the file's; returns how many matched.

    Raises:
        VerifyError: on the first object that is missing, differs in size or in content.
    """
    verified: list[str] = []
    run_bounded(partial(_verify_one, store, item, verified) for item in files)
    return len(verified)


def _marker_owner(store: S3Store) -> str | None:
    """The install id the bucket's marker names; ``None`` when there is no marker.

    Raises:
        MoveRefusedError: the marker is there and cannot be read or is not ours to parse.
    """
    try:
        with store.open_read(MARKER_KEY) as body:
            data = json.loads(body.read())
        owner = data['install_id']
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError) as exc:
        msg = f'the bucket marker {MARKER_KEY!r} cannot be understood ({type(exc).__name__})'
        raise MoveRefusedError(msg) from exc
    if not isinstance(owner, str):
        raise MoveRefusedError(f'the bucket marker {MARKER_KEY!r} names no install')
    return owner


def claim_bucket(store: S3Store, install_id: str, keys: frozenset[str], *, write: bool) -> None:
    """Refuse a bucket that is not this install's; with ``write`` set, put this install's marker in it.

    A bucket is this install's when its marker names ``install_id`` (a resumed move), or when it holds
    no marker and nothing but keys of the folder being moved. Listing stops at the first other key.

    Raises:
        MoveRefusedError: another install's marker, an object that is not of this install, or a listing
            or marker that could not be read (an unreadable bucket is never assumed empty).
    """
    try:
        owner = _marker_owner(store)
        if owner is None:
            foreign = next((key for key in store.list_keys() if key not in keys), None)
        elif owner != install_id:
            msg = (
                f'the bucket belongs to another install (its marker {MARKER_KEY!r} names {owner!r}, '
                f'this install is {install_id!r}): use a bucket of your own'
            )
            raise MoveRefusedError(msg)
        else:
            foreign = None
        if foreign is not None:
            msg = (
                f"the bucket already holds objects that are not this install's (for example {foreign!r}): "
                "two installs in one bucket would delete each other's files; use an empty bucket"
            )
            raise MoveRefusedError(msg)
        if write and owner is None:
            store.write_atomic(MARKER_KEY, json.dumps({'install_id': install_id}).encode())
    except (ObjectStoreError, BotoCoreError, ClientError, OSError) as exc:
        msg = (
            f'the bucket could not be listed or its marker written ({type(exc).__name__}), so it is '
            'refused: an unreadable bucket is not assumed to be empty'
        )
        raise MoveRefusedError(msg) from exc


def move_store(
    root: Path, store: S3Store, *, install_id: str, dry_run: bool, switch: Callable[[], None]
) -> MoveResult:
    """Steps 1 to 5 above. ``switch`` runs only after every file verified; if it raises, the move failed.

    Raises:
        MoveRefusedError: the folder holds no file, or is not a folder; the bucket is not this install's.
        BucketVersioningError: the bucket keeps old versions or cannot say.
        ConflictError | VerifyError: a different object is in the way; an object read back differs.
    """
    if not root.is_dir():
        raise MoveRefusedError(f'the local store {str(root)!r} is not a folder')
    store.check_unversioned()
    found = inventory(root)
    if not found.files:
        msg = (
            f'the local store {str(root)!r} holds no file: nothing to move (an empty folder may be a '
            'store that is not mounted)'
        )
        raise MoveRefusedError(msg)
    claim_bucket(store, install_id, frozenset(f.key for f in found.files), write=not dry_run)
    result = MoveResult(
        files=len(found.files),
        total_bytes=found.total_bytes,
        skipped=len(found.skipped),
        copied=0,
        already_there=0,
        verified=0,
        switched=False,
    )
    if dry_run:
        return result
    copied, present = copy_files(store, found.files)
    verified = verify_files(store, found.files)
    switch()
    return MoveResult(
        **{
            **asdict(result),
            'copied': copied,
            'already_there': present,
            'verified': verified,
            'switched': True,
        }
    )


def switch_install(
    new: Mapping[str, str],
    old: Mapping[str, str],
    write_env: Callable[[Mapping[str, str]], None],
    write_state: Callable[[Mapping[str, str]], None],
) -> None:
    """Point the install at the bucket: ``new`` into ``.env`` first, then into the installer state. A
    failing state writer puts ``old`` back into ``.env`` and raises, so the install stays on its local
    store; if that undo fails too the error says the ``.env`` needs a look.

    Raises:
        MoveError: a writer failed.
    """
    write_env(new)
    try:
        write_state(new)
    except Exception as exc:
        try:
            write_env(old)
        except Exception as undo:
            msg = (
                f'the install state could not be switched ({exc}) and the .env lines could not be put '
                f'back ({undo}): set {", ".join(sorted(old))} back to their old values by hand'
            )
            raise MoveError(msg) from undo
        raise MoveError(
            f'the install state could not be switched ({exc}); the .env is as it was'
        ) from exc


def _bucket_of(url: str) -> str:
    bucket = url.removeprefix('s3://') if url.startswith('s3://') else ''
    if not bucket or '/' in bucket:
        raise MoveRefusedError(f'--to must be s3://<bucket> with no path (got {url!r})')
    return bucket


def _credential(path: str | None) -> str | None:
    if path is None:
        return None
    try:
        text = Path(path).read_text(encoding='utf-8').strip()
    except OSError as exc:
        raise MoveRefusedError(
            f'the key file {path!r} cannot be read ({type(exc).__name__})'
        ) from exc
    if not text:
        raise MoveRefusedError(f'the key file {path!r} is empty')
    return text


def _settings(args: argparse.Namespace, scratch: Path) -> S3StoreSettings:
    if (args.access_key_id_file is None) != (args.secret_key_file is None):
        raise MoveRefusedError('give both --access-key-id-file and --secret-key-file, or neither')
    if args.endpoint and args.endpoint.startswith('http://') and not args.allow_http:
        raise MoveRefusedError('a plain http:// --endpoint needs --allow-http (local test servers)')
    return S3StoreSettings(
        bucket=_bucket_of(args.to),
        endpoint_url=args.endpoint or None,
        region=args.region or s3_region(),
        access_key_id=_credential(args.access_key_id_file),
        secret_access_key=_credential(args.secret_key_file),
        scratch_root=scratch,
    )


def _env_values(args: argparse.Namespace) -> dict[str, str]:
    values = {
        STORAGE_URL_VAR: args.to,
        S3_ENDPOINT_VAR: args.endpoint or '',
        S3_ALLOW_HTTP_VAR: 'true' if args.allow_http else 'false',
    }
    if args.region:
        values[S3_REGION_VAR] = args.region
    return values


def _emit(kind: str, values: Mapping[str, str]) -> None:
    for name, value in values.items():
        print(f'{kind} {name}={value}')


def _install_id(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f'not an install id (a UUID): {value!r}') from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Move the local file store into a bucket.')
    parser.add_argument('--to', required=True, help='the bucket: s3://<bucket>')
    parser.add_argument('--endpoint', help='the S3 endpoint URL (blank: Amazon S3)')
    parser.add_argument(
        '--region', help='the bucket region (default: OP_STORAGE_S3_REGION, then AWS_REGION)'
    )
    parser.add_argument('--access-key-id-file', help='file holding the access key id')
    parser.add_argument('--secret-key-file', help='file holding the secret access key')
    parser.add_argument(
        '--install-id', required=True, type=_install_id, help="this install's id (a UUID)"
    )
    parser.add_argument('--allow-http', action='store_true', help='accept a plain http:// endpoint')
    parser.add_argument('--dry-run', action='store_true', help='count the files, write nothing')
    parser.add_argument('--yes', action='store_true', help='copy, verify and switch')
    return parser


def _run(args: argparse.Namespace) -> int:
    if store_is_bucket():
        raise MoveRefusedError('the store is already in a bucket; nothing to move')
    root = store_local_dir()
    if root is None:
        raise MoveRefusedError(f'{STORAGE_URL_VAR} is not set to a file:// folder: nothing to move')
    with tempfile.TemporaryDirectory(prefix='op-storage-move-') as scratch:
        store = s3_store(_settings(args, Path(scratch)))
        new = _env_values(args)
        old = {name: os.environ.get(name, '') for name in new}
        switch = partial(switch_install, new, old, partial(_emit, 'ENV'), partial(_emit, 'STATE'))
        confirmed = args.yes and not args.dry_run
        result = move_store(
            root, store, install_id=args.install_id, dry_run=not confirmed, switch=switch
        )
    print(json.dumps(asdict(result)))
    if not confirmed and not args.dry_run:
        print(
            'refusing: re-run with --yes to copy these files and switch the store', file=sys.stderr
        )
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except MoveRefusedError as exc:
        print(f'refusing: {exc}', file=sys.stderr)
        return 2
    except (
        MoveError,
        BucketVersioningError,
        EnvError,
        OSError,
        ObjectStoreError,
        BotoCoreError,
        ClientError,
        S3UploadFailedError,
    ) as exc:
        print(f'the move stopped and the install stays on its local store: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
