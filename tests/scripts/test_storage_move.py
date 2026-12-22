"""``scripts.storage.move``: copy a local store into a bucket, verify every file, then switch.

The bucket is the in-memory fake behind ``S3Store`` (it keeps the user metadata an upload carries); two
tests put the real botocore ``Stubber`` under ``put_file`` and ``head`` to pin what goes on the wire.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
from botocore.stub import ANY, Stubber
from fixtures.fake_bucket import BUCKET, FakeBucketClient

from scripts.storage import move
from scripts.storage.move import (
    MARKER_KEY,
    ConflictError,
    MoveError,
    MoveRefusedError,
    VerifyError,
    inventory,
    move_store,
    switch_install,
)
from src.clients.s3_client import make_s3_client
from src.clients.storage.s3 import BucketVersioningError, S3Store


if TYPE_CHECKING:
    from src.config.storage import S3StoreSettings

ORIGINAL = b'photo bytes ' * 100
INSTALL_ID = '6f1c1f0e-3b0a-4a55-9d6a-2f6f0f4f7a10'
OTHER_INSTALL_ID = '0b9d8f52-7c34-4e0c-8a1e-5d2a6a9c1b33'


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MetadataBucket(FakeBucketClient):
    """The fake bucket plus what S3 does with ``ExtraArgs['Metadata']`` and ``HeadObject``."""

    def __init__(self) -> None:
        super().__init__()
        self.metadata: dict[str, dict[str, str]] = {}
        self.versioning: dict[str, str] = {}
        self.corrupt_reads: set[str] = set()

    def upload_file(self, filename: str, bucket: str, key: str, **options: Any) -> None:
        super().upload_file(filename, bucket, key, **options)
        self.metadata[key] = dict(options.get('ExtraArgs', {}).get('Metadata', {}))

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        head = super().head_object(Bucket=Bucket, Key=Key)
        return {**head, 'Metadata': self.metadata.get(Key, {})}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        found = super().get_object(Bucket=Bucket, Key=Key)
        if Key in self.corrupt_reads:
            data = b'X' + self.objects[Key][1:]
            return {'Body': StreamingBody(io.BytesIO(data), len(data))}
        return found

    def get_bucket_versioning(self, *, Bucket: str) -> dict[str, str]:
        return self.versioning


def _store_folder(tmp_path: Path) -> Path:
    root = tmp_path / 'store'
    originals = root / 'projects' / '7' / 'originals' / 'ab'
    originals.mkdir(parents=True)
    (originals / _sha(ORIGINAL)).write_bytes(ORIGINAL)
    derived = root / 'projects' / '7' / 'derived' / 'crops'
    derived.mkdir(parents=True)
    (derived / 'a.jpg').write_bytes(b'crop a')
    (root / 'projects' / '7' / 'derived' / 'big.bin').write_bytes(b'0123456789' * 50_000)
    return root


def _bucket_store(
    tmp_path: Path, client: MetadataBucket | None = None
) -> tuple[S3Store, MetadataBucket]:
    fake = client or MetadataBucket()
    return S3Store(fake, BUCKET, tmp_path / 'scratch'), fake


class _Switch:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1


def test_the_inventory_lists_files_and_leaves_out_links_and_half_written_files(
    tmp_path: Path,
) -> None:
    root = _store_folder(tmp_path)
    (root / 'projects' / '7' / 'derived' / 'current').symlink_to(
        root / 'projects' / '7' / 'derived' / 'crops'
    )
    (root / 'projects' / '7' / 'derived' / 'crops' / 'b.jpg#12').write_bytes(b'staged')
    (root / 'projects' / '7' / 'derived' / 'crops' / '.c.json.x1.tmp').write_bytes(b'half')

    found = inventory(root)

    assert [f.key for f in found.files] == [
        'projects/7/derived/big.bin',
        'projects/7/derived/crops/a.jpg',
        f'projects/7/originals/ab/{_sha(ORIGINAL)}',
    ]
    assert found.total_bytes == 500_000 + len(b'crop a') + len(ORIGINAL)
    assert found.skipped == (
        'projects/7/derived/crops/.c.json.x1.tmp',
        'projects/7/derived/crops/b.jpg#12',
        'projects/7/derived/current',
    )


def test_the_readable_tree_is_left_out_of_the_move_and_counted(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    original = root / 'projects' / '7' / 'originals' / 'ab' / _sha(ORIGINAL)
    link = root / 'readable' / 'cars' / '2024' / 'a.jpg'
    link.parent.mkdir(parents=True)
    link.hardlink_to(original)
    # only the top folder of the store is the tree; a folder of that name further down is a file like any
    deeper = root / 'projects' / '7' / 'derived' / 'readable' / 'b.json'
    deeper.parent.mkdir()
    deeper.write_bytes(b'{}')
    store, client = _bucket_store(tmp_path)

    result = move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=_Switch())

    assert not [key for key in client.objects if key.startswith('readable/')]
    assert 'projects/7/derived/readable/b.json' in client.objects
    assert [k for k, data in client.objects.items() if data == ORIGINAL] == [
        f'projects/7/originals/ab/{_sha(ORIGINAL)}'
    ]
    assert (result.files, result.copied, result.verified, result.skipped) == (4, 4, 4, 1)
    assert inventory(root).skipped == ('readable/cars/2024/a.jpg',)


def test_a_dry_run_counts_and_writes_nothing(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    switch = _Switch()

    result = move_store(root, store, install_id=INSTALL_ID, dry_run=True, switch=switch)

    assert (result.files, result.total_bytes, result.copied, result.switched) == (
        3,
        500_000 + 6 + len(ORIGINAL),
        0,
        False,
    )
    assert client.objects == {}
    assert [
        name for name, _ in client.calls if name in {'upload_file', 'put_object', 'delete'}
    ] == []
    assert switch.calls == 0


def test_every_file_is_copied_to_its_relative_key_with_its_sha256_and_read_back(
    tmp_path: Path,
) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    switch = _Switch()

    result = move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=switch)

    assert (result.copied, result.already_there, result.verified, result.switched) == (
        3,
        0,
        3,
        True,
    )
    key = f'projects/7/originals/ab/{_sha(ORIGINAL)}'
    assert client.objects[key] == ORIGINAL
    assert client.metadata[key] == {'sha256': _sha(ORIGINAL)}
    assert set(client.objects) == {item.key for item in inventory(root).files} | {MARKER_KEY}
    assert switch.calls == 1


def test_a_different_object_in_the_bucket_stops_the_move_and_nothing_is_switched(
    tmp_path: Path,
) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    key = 'projects/7/derived/crops/a.jpg'
    client.put(key, b'someone else wrote this')
    switch = _Switch()

    with pytest.raises(ConflictError, match='nothing was overwritten'):
        move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=switch)

    assert client.objects[key] == b'someone else wrote this'
    assert key not in client.log
    assert switch.calls == 0


def test_an_object_of_the_same_size_without_the_recorded_hash_is_a_conflict(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    key = 'projects/7/derived/crops/a.jpg'
    client.put(key, b'crop b')
    assert len(client.objects[key]) == len(b'crop a')

    with pytest.raises(ConflictError):
        move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=_Switch())

    assert client.objects[key] == b'crop b'


def test_one_corrupted_read_back_stops_the_switch(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    client.corrupt_reads.add('projects/7/derived/crops/a.jpg')
    switch = _Switch()

    with pytest.raises(VerifyError, match='read back from the bucket has SHA-256'):
        move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=switch)

    assert switch.calls == 0


def test_an_object_missing_at_verify_stops_the_switch(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    files = inventory(root).files
    move.copy_files(store, files)
    del client.objects[files[0].key]

    with pytest.raises(VerifyError, match='is not in the bucket'):
        move.verify_files(store, files)


def test_a_rerun_after_a_kill_copies_only_what_is_missing(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    files = inventory(root).files
    move.copy_files(store, files[:2])
    client.log.clear()
    switch = _Switch()

    result = move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=switch)

    assert client.log == [MARKER_KEY, files[2].key]
    assert (result.copied, result.already_there, result.verified, result.switched) == (
        1,
        2,
        3,
        True,
    )
    assert switch.calls == 1


def test_a_failed_transfer_is_raised_and_nothing_is_switched(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    client.fail_uploads = {'projects/7/derived/crops/a.jpg'}
    switch = _Switch()

    with pytest.raises(Exception, match=r'upload of projects/7/derived/crops/a\.jpg failed'):
        move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=switch)

    assert switch.calls == 0


def test_a_versioned_bucket_is_refused_before_anything_is_listed_or_sent(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    client.versioning = {'Status': 'Suspended'}

    with pytest.raises(BucketVersioningError, match='keeps old versions'):
        move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=_Switch())

    assert client.calls == []


def test_an_empty_or_missing_store_folder_is_refused(tmp_path: Path) -> None:
    store, _ = _bucket_store(tmp_path)
    empty = tmp_path / 'empty'
    empty.mkdir()

    with pytest.raises(MoveRefusedError, match='holds no file'):
        move_store(empty, store, install_id=INSTALL_ID, dry_run=False, switch=_Switch())
    with pytest.raises(MoveRefusedError, match='is not a folder'):
        move_store(
            tmp_path / 'missing', store, install_id=INSTALL_ID, dry_run=False, switch=_Switch()
        )


def test_a_failing_switch_is_a_failed_move(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, _ = _bucket_store(tmp_path)

    def refuse() -> None:
        raise MoveError('the .env is read only')

    with pytest.raises(MoveError, match='read only'):
        move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=refuse)


NEW = {'OP_STORAGE_URL': 's3://photos', 'OP_STORAGE_S3_ENDPOINT': 'https://s3.example'}
OLD = {'OP_STORAGE_URL': 'file:///data/store', 'OP_STORAGE_S3_ENDPOINT': ''}


def test_the_switch_writes_the_env_first_and_then_the_state() -> None:
    order: list[tuple[str, dict[str, str]]] = []

    switch_install(
        NEW,
        OLD,
        lambda values: order.append(('env', dict(values))),
        lambda values: order.append(('state', dict(values))),
    )

    assert order == [('env', NEW), ('state', NEW)]


def test_a_failing_state_writer_puts_the_env_back() -> None:
    written: list[dict[str, str]] = []

    def state(_: Any) -> None:
        raise OSError('disk full')

    with pytest.raises(MoveError, match=r'the \.env is as it was'):
        switch_install(NEW, OLD, lambda values: written.append(dict(values)), state)

    assert written == [NEW, OLD]


def test_a_failing_undo_names_the_lines_to_fix_by_hand() -> None:
    calls = 0

    def env(_: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('gone')

    def state(_: Any) -> None:
        raise OSError('disk full')

    with pytest.raises(MoveError, match='OP_STORAGE_S3_ENDPOINT, OP_STORAGE_URL'):
        switch_install(NEW, OLD, env, state)


# --- a bucket that is not this install's ---


def _marker(install_id: str) -> bytes:
    return json.dumps({'install_id': install_id}).encode()


def test_a_bucket_holding_objects_of_another_install_is_refused_before_anything_is_written(
    tmp_path: Path,
) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    client.put('projects/1/originals/aa/someone-elses', b'theirs')
    switch = _Switch()

    with pytest.raises(MoveRefusedError, match="not this install's"):
        move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=switch)

    assert client.log == []
    assert MARKER_KEY not in client.objects
    assert switch.calls == 0


def test_a_dry_run_refuses_a_foreign_bucket_too_and_writes_no_marker(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    client.put('other/file', b'theirs')

    with pytest.raises(MoveRefusedError):
        move_store(root, store, install_id=INSTALL_ID, dry_run=True, switch=_Switch())

    assert client.log == []


def test_a_marker_of_another_install_refuses_even_when_the_keys_match(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    client.put(MARKER_KEY, _marker(OTHER_INSTALL_ID))

    with pytest.raises(MoveRefusedError, match='belongs to another install'):
        move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=_Switch())

    assert client.log == []


def test_an_unreadable_marker_refuses(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    client.put(MARKER_KEY, b'not json')

    with pytest.raises(MoveRefusedError, match='cannot be understood'):
        move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=_Switch())


def test_an_empty_bucket_gets_the_marker_before_the_first_copy(tmp_path: Path) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)

    move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=_Switch())

    assert client.log[0] == MARKER_KEY
    assert json.loads(client.objects[MARKER_KEY]) == {'install_id': INSTALL_ID}


def test_a_resumed_move_of_the_same_install_works_with_objects_outside_the_folder(
    tmp_path: Path,
) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    client.put(MARKER_KEY, _marker(INSTALL_ID))
    client.put('projects/7/derived/removed-since.jpg', b'a file deleted from the folder')
    move.copy_files(store, inventory(root).files[:1])
    client.log.clear()

    result = move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=_Switch())

    assert result.switched
    assert MARKER_KEY not in client.log


def test_a_cut_short_move_without_a_marker_resumes_when_every_key_is_the_folders(
    tmp_path: Path,
) -> None:
    root = _store_folder(tmp_path)
    store, _client = _bucket_store(tmp_path)
    move.copy_files(store, inventory(root).files[:2])

    result = move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=_Switch())

    assert (result.copied, result.already_there) == (1, 2)


def test_an_unreadable_listing_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _store_folder(tmp_path)
    store, client = _bucket_store(tmp_path)
    denied = ClientError(
        {'Error': {'Code': 'AccessDenied'}, 'ResponseMetadata': {'HTTPStatusCode': 403}},
        'ListObjectsV2',
    )

    def fail(*_: Any, **__: Any) -> None:
        raise denied

    monkeypatch.setattr(client, 'get_paginator', fail)

    with pytest.raises(MoveRefusedError, match='not assumed to be empty'):
        move_store(root, store, install_id=INSTALL_ID, dry_run=False, switch=_Switch())

    assert client.log == []


def test_the_command_refuses_a_foreign_bucket_with_exit_two(
    command: MetadataBucket, capsys: pytest.CaptureFixture[str]
) -> None:
    command.put('projects/1/originals/aa/someone-elses', b'theirs')

    assert move.main(['--install-id', INSTALL_ID, '--to', 's3://photos', '--yes']) == 2
    assert "not this install's" in capsys.readouterr().err


def test_an_install_id_that_is_not_a_uuid_is_refused() -> None:
    with pytest.raises(SystemExit):
        move.main(['--install-id', 'abc', '--to', 's3://photos'])


# --- the wire: boto3's managed upload and HeadObject under the real Stubber ---


def _stubbed() -> tuple[S3Store, Stubber]:
    client = make_s3_client(
        endpoint_url='http://127.0.0.1:9000',
        region='us-east-1',
        path_style=True,
        pool=4,
        access_key_id='id',
        secret_access_key='secret',
    )
    stubber = Stubber(client)
    stubber.activate()
    return S3Store(client, BUCKET, Path('/nonexistent-scratch')), stubber


def test_put_file_sends_the_sha256_as_user_metadata(tmp_path: Path) -> None:
    store, stubber = _stubbed()
    source = tmp_path / 'a.bin'
    source.write_bytes(b'crop a')
    stubber.add_response(
        'put_object',
        {},
        {
            'Bucket': BUCKET,
            'Key': 'projects/7/a.bin',
            'Body': ANY,
            'ChecksumAlgorithm': ANY,
            'Metadata': {'sha256': _sha(b'crop a')},
        },
    )

    store.put_file(source, 'projects/7/a.bin', {'sha256': _sha(b'crop a')})

    stubber.assert_no_pending_responses()


def test_head_returns_the_size_and_the_metadata_and_a_missing_key_is_file_not_found() -> None:
    store, stubber = _stubbed()
    stubber.add_response(
        'head_object',
        {'ContentLength': 6, 'Metadata': {'sha256': 'abc'}},
        {'Bucket': BUCKET, 'Key': 'projects/7/a.bin'},
    )
    stubber.add_client_error('head_object', 'NoSuchKey', http_status_code=404)

    assert store.head('projects/7/a.bin') == (6, {'sha256': 'abc'})
    with pytest.raises(FileNotFoundError):
        store.head('projects/7/b.bin')
    stubber.assert_no_pending_responses()


# --- the command line ---


def _env_for_a_local_store(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{root}')
    monkeypatch.delenv('OP_STORAGE_S3_ENDPOINT', raising=False)


@pytest.fixture
def command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MetadataBucket:
    """The command line over the fake bucket, with a local store folder in the environment."""
    root = _store_folder(tmp_path)
    _env_for_a_local_store(monkeypatch, root)
    client = MetadataBucket()
    monkeypatch.setattr(
        move, 's3_store', lambda settings: S3Store(client, settings.bucket, settings.scratch_root)
    )
    return client


def test_without_yes_the_command_counts_and_refuses(
    command: MetadataBucket, capsys: pytest.CaptureFixture[str]
) -> None:
    assert move.main(['--install-id', INSTALL_ID, '--to', 's3://photos']) == 2
    out = capsys.readouterr()
    assert json.loads(out.out)['files'] == 3
    assert 'refusing: re-run with --yes' in out.err
    assert command.objects == {}


def test_dry_run_exits_clean_and_writes_nothing(
    command: MetadataBucket, capsys: pytest.CaptureFixture[str]
) -> None:
    assert move.main(['--install-id', INSTALL_ID, '--to', 's3://photos', '--dry-run']) == 0
    assert json.loads(capsys.readouterr().out)['copied'] == 0
    assert command.objects == {}


def test_yes_copies_verifies_and_prints_the_lines_the_installer_applies(
    command: MetadataBucket, capsys: pytest.CaptureFixture[str]
) -> None:
    code = move.main(
        [
            '--install-id',
            INSTALL_ID,
            '--to',
            's3://photos',
            '--endpoint',
            'https://s3.example',
            '--region',
            'eu-west-1',
            '--yes',
        ]
    )

    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    assert len(command.objects) == 4
    assert [line for line in lines if line.startswith('ENV ')] == [
        'ENV OP_STORAGE_URL=s3://photos',
        'ENV OP_STORAGE_S3_ENDPOINT=https://s3.example',
        'ENV OP_STORAGE_S3_ALLOW_HTTP=false',
        'ENV OP_STORAGE_S3_REGION=eu-west-1',
    ]
    assert json.loads(lines[-1])['switched'] is True


def test_a_failed_verify_exits_one_and_prints_no_switch_line(
    command: MetadataBucket, capsys: pytest.CaptureFixture[str]
) -> None:
    command.corrupt_reads.add('projects/7/derived/crops/a.jpg')

    assert move.main(['--install-id', INSTALL_ID, '--to', 's3://photos', '--yes']) == 1
    out = capsys.readouterr()
    assert 'ENV ' not in out.out
    assert 'the install stays on its local store' in out.err


def test_a_store_already_in_a_bucket_is_refused(
    command: MetadataBucket, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 's3://elsewhere')

    assert move.main(['--install-id', INSTALL_ID, '--to', 's3://photos', '--yes']) == 2
    assert 'already in a bucket' in capsys.readouterr().err


@pytest.mark.parametrize(
    ('extra', 'message'),
    [
        (['--install-id', INSTALL_ID, '--to', 's3://photos/path'], 'no path'),
        (['--install-id', INSTALL_ID, '--to', 'photos'], 'no path'),
        (
            ['--install-id', INSTALL_ID, '--to', 's3://photos', '--endpoint', 'http://s3.example'],
            '--allow-http',
        ),
        (['--install-id', INSTALL_ID, '--to', 's3://photos', '--access-key-id-file', '/x'], 'both'),
    ],
)
def test_bad_options_are_refused_before_anything_is_sent(
    command: MetadataBucket, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    assert move.main([*extra, '--yes']) == 2
    assert message in capsys.readouterr().err
    assert command.calls == []


def test_key_files_are_read_into_the_client_settings(
    command: MetadataBucket, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    key_id, secret = tmp_path / 'id', tmp_path / 'secret'
    key_id.write_text('AKIA-TEST\n')
    secret.write_text('s3cr3t\n')
    seen: list[S3StoreSettings] = []

    def build(settings: S3StoreSettings) -> S3Store:
        seen.append(settings)
        return S3Store(command, settings.bucket, settings.scratch_root)

    monkeypatch.setattr(move, 's3_store', build)

    assert (
        move.main(
            [
                '--install-id',
                INSTALL_ID,
                '--to',
                's3://photos',
                '--access-key-id-file',
                str(key_id),
                '--secret-key-file',
                str(secret),
                '--dry-run',
            ]
        )
        == 0
    )
    assert (seen[0].access_key_id, seen[0].secret_access_key) == ('AKIA-TEST', 's3cr3t')
