"""`--upload-direct` and `--s3-public-endpoint`: direct upload to the bucket is chosen at install.

The two options write `OP_UPLOAD_DIRECT` and `OP_STORAGE_S3_PUBLIC_ENDPOINT` the way `--storage` writes
its settings, are refused with one sentence when the storage has no bucket, and are shown by
`openprocessor config show`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from _setup_dry_run_helpers import configure, dry, env_file
from test_cli_project import cli
from test_storage_option import _bucket_args


if TYPE_CHECKING:
    from pathlib import Path

    from installer_harness import Shimmed

LOCAL_REFUSAL = 'needs a bucket'


def _install(shimmed: Shimmed, *extra: str) -> Path:
    result = configure(shimmed, *extra)
    assert result.returncode == 0, result.stderr
    (shimmed.state / 'allow_mutations').unlink()
    return (shimmed.root / 'inst').resolve()


# --- what the options write --------------------------------------------------------


def test_direct_upload_is_off_unless_asked(shimmed: Shimmed) -> None:
    assert configure(shimmed, *_bucket_args(shimmed.root)).returncode == 0
    env = env_file(shimmed)
    assert 'OP_UPLOAD_DIRECT' not in env
    assert 'OP_STORAGE_S3_PUBLIC_ENDPOINT' not in env


def test_a_bucket_with_direct_upload_writes_the_switch(shimmed: Shimmed) -> None:
    result = configure(shimmed, *_bucket_args(shimmed.root), '--upload-direct')
    assert result.returncode == 0, result.stderr
    env = env_file(shimmed)
    assert env['OP_UPLOAD_DIRECT'] == 'true'
    assert 'OP_STORAGE_S3_PUBLIC_ENDPOINT' not in env
    assert 'CORS' in result.stdout + result.stderr


def test_a_bucket_takes_a_public_endpoint(shimmed: Shimmed) -> None:
    args = [
        *_bucket_args(shimmed.root),
        '--storage-endpoint',
        'https://s3.internal.example.org',
        '--upload-direct',
        '--s3-public-endpoint',
        'https://s3.example.org',
    ]
    assert configure(shimmed, *args).returncode == 0
    env = env_file(shimmed)
    assert env['OP_UPLOAD_DIRECT'] == 'true'
    assert env['OP_STORAGE_S3_PUBLIC_ENDPOINT'] == 'https://s3.example.org'


def test_the_local_s3_server_gets_a_browser_address_from_its_port(shimmed: Shimmed) -> None:
    assert configure(shimmed, '--storage', 'local-s3', '--upload-direct').returncode == 0
    env = env_file(shimmed)
    assert env['OP_UPLOAD_DIRECT'] == 'true'
    assert env['OP_STORAGE_S3_PUBLIC_ENDPOINT'] == f'http://127.0.0.1:{env["S3_LOCAL_PORT"]}'


def test_a_rerun_knows_the_plain_http_address_on_record(shimmed: Shimmed) -> None:
    http = {'OP_ALLOW_HTTP_STORAGE': '1'}
    bucket = _bucket_args(shimmed.root)
    first = configure(shimmed, *bucket, '--storage-endpoint', 'http://minio.lan:9000', **http)
    assert first.returncode == 0, first.stderr
    args = ('--upload-direct', '--s3-public-endpoint', 'http://minio.lan:9000')
    again = configure(shimmed, *bucket, *args, **http)
    assert again.returncode == 0, again.stderr
    assert env_file(shimmed)['OP_STORAGE_S3_ENDPOINT'] == 'http://minio.lan:9000'


def test_an_explicit_public_endpoint_beats_the_local_s3_default(shimmed: Shimmed) -> None:
    result = configure(
        shimmed,
        '--storage',
        'local-s3',
        '--upload-direct',
        '--s3-public-endpoint',
        'https://photos.example.org',
    )
    assert result.returncode == 0, result.stderr
    assert env_file(shimmed)['OP_STORAGE_S3_PUBLIC_ENDPOINT'] == 'https://photos.example.org'


def test_a_rerun_without_the_options_keeps_them(shimmed: Shimmed) -> None:
    assert configure(shimmed, '--storage', 'local-s3', '--upload-direct').returncode == 0
    before = env_file(shimmed)
    assert configure(shimmed).returncode == 0
    after = env_file(shimmed)
    for key in ('OP_UPLOAD_DIRECT', 'OP_STORAGE_S3_PUBLIC_ENDPOINT'):
        assert after[key] == before[key]


def test_no_upload_direct_turns_it_off_on_a_rerun(shimmed: Shimmed) -> None:
    assert configure(shimmed, '--storage', 'local-s3', '--upload-direct').returncode == 0
    assert configure(shimmed, '--no-upload-direct').returncode == 0
    assert env_file(shimmed)['OP_UPLOAD_DIRECT'] == 'false'


def test_dry_run_prints_the_lines(shimmed: Shimmed) -> None:
    result = dry(shimmed, '--storage', 'local-s3', '--upload-direct')
    assert result.returncode == 0, result.stderr
    assert 'DRY: set OP_UPLOAD_DIRECT=true' in result.stdout
    assert 'DRY: set OP_STORAGE_S3_PUBLIC_ENDPOINT=http://127.0.0.1:4614' in result.stdout


# --- refusals ----------------------------------------------------------------------


@pytest.mark.parametrize('storage', [[], ['--storage', 'local']])
def test_direct_upload_with_local_folders_is_refused(shimmed: Shimmed, storage: list[str]) -> None:
    result = dry(shimmed, *storage, '--upload-direct')
    assert result.returncode == 2
    assert LOCAL_REFUSAL in result.stderr
    assert not (shimmed.root / 'inst').exists()


def test_direct_upload_on_an_installed_local_product_is_refused(shimmed: Shimmed) -> None:
    assert configure(shimmed).returncode == 0
    before = (shimmed.root / 'inst' / '.env').read_text()
    result = configure(shimmed, '--upload-direct')
    assert result.returncode == 2
    assert LOCAL_REFUSAL in result.stderr
    assert (shimmed.root / 'inst' / '.env').read_text() == before


def test_a_public_endpoint_needs_direct_upload(shimmed: Shimmed) -> None:
    result = dry(shimmed, '--storage', 'local-s3', '--s3-public-endpoint', 'https://s3.example.org')
    assert result.returncode == 2
    assert '--upload-direct' in result.stderr


def test_a_public_endpoint_is_an_http_url(shimmed: Shimmed) -> None:
    result = dry(
        shimmed,
        '--storage',
        'local-s3',
        '--upload-direct',
        '--s3-public-endpoint',
        's3.example.org',
    )
    assert result.returncode == 2
    assert 'must be an http(s) URL' in result.stderr


def test_the_two_switches_do_not_mix(shimmed: Shimmed) -> None:
    result = dry(
        shimmed,
        '--storage',
        'local-s3',
        '--no-upload-direct',
        '--s3-public-endpoint',
        'https://s3.example.org',
    )
    assert result.returncode == 2
    assert '--no-upload-direct' in result.stderr


def test_a_plain_http_public_endpoint_needs_a_plain_http_store(shimmed: Shimmed) -> None:
    args = [
        *_bucket_args(shimmed.root),
        '--upload-direct',
        '--s3-public-endpoint',
        'http://s3.example.org',
    ]
    result = configure(shimmed, *args, OP_ALLOW_HTTP_STORAGE='1')
    assert result.returncode == 2
    assert 'use an https:// address' in result.stderr


# --- config show -------------------------------------------------------------------


@pytest.mark.parametrize(
    ('args', 'line'),
    [
        ([], 'upload: through the API'),
        (
            ['--storage', 'local-s3', '--upload-direct'],
            'upload: direct to the bucket, the browser reaches it at http://127.0.0.1:4614',
        ),
        (
            [
                '--storage',
                'local-s3',
                '--upload-direct',
                '--s3-public-endpoint',
                'https://s3.example.org',
            ],
            'upload: direct to the bucket, the browser reaches it at https://s3.example.org',
        ),
    ],
)
def test_config_show_prints_the_upload_line(shimmed: Shimmed, args: list[str], line: str) -> None:
    inst = _install(shimmed, *args)
    result = cli(shimmed, inst, 'config', 'show')
    assert result.returncode == 0, result.stderr
    assert [ln for ln in result.stdout.splitlines() if ln.startswith('upload:')] == [line]
