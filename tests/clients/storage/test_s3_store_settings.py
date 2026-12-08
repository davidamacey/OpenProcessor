"""The Python settings of a bucket ``store`` root: the same names the Rust side reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.config.env import EnvError
from src.config.storage import scratch_root, store_is_bucket, store_local_dir, store_s3_settings


if TYPE_CHECKING:
    from pathlib import Path

_VARS = (
    'OP_STORAGE_URL',
    'OP_STORAGE_S3_ENDPOINT',
    'OP_STORAGE_S3_ALLOW_HTTP',
    'OP_STORAGE_S3_REGION',
    'OP_STORAGE_S3_ACCESS_KEY_ID_FILE',
    'OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE',
    'OP_STORAGE_SCRATCH_ROOT',
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in _VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('OP_STORAGE_URL', 's3://photos')
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(tmp_path / 'scratch'))


def test_store_is_bucket_follows_the_url(monkeypatch: pytest.MonkeyPatch) -> None:
    assert store_is_bucket()
    assert store_local_dir() is None
    monkeypatch.setenv('OP_STORAGE_URL', 'file:///data/store')
    assert not store_is_bucket()
    monkeypatch.delenv('OP_STORAGE_URL')
    assert not store_is_bucket()


def test_defaults_are_amazon_s3_in_us_east_1_with_the_default_credential_chain(
    tmp_path: Path,
) -> None:
    settings = store_s3_settings()
    assert settings.bucket == 'photos'
    assert settings.endpoint_url is None
    assert settings.region == 'us-east-1'
    assert (settings.access_key_id, settings.secret_access_key) == (None, None)
    assert settings.scratch_root == tmp_path / 'scratch'


def test_an_http_endpoint_needs_the_allow_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_STORAGE_S3_ENDPOINT', 'http://minio:9000')
    with pytest.raises(EnvError, match=r'OP_STORAGE_S3_ENDPOINT.*OP_STORAGE_S3_ALLOW_HTTP'):
        store_s3_settings()
    monkeypatch.setenv('OP_STORAGE_S3_ALLOW_HTTP', 'true')
    assert store_s3_settings().endpoint_url == 'http://minio:9000'


def test_an_https_endpoint_and_a_region_are_taken_as_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_STORAGE_S3_ENDPOINT', 'https://s3.example.org')
    monkeypatch.setenv('OP_STORAGE_S3_REGION', 'eu-west-1')
    settings = store_s3_settings()
    assert (settings.endpoint_url, settings.region) == ('https://s3.example.org', 'eu-west-1')


@pytest.mark.parametrize('url', ['s3://', 's3:///x', 's3://bucket/prefix'])
def test_a_bad_bucket_url_is_a_named_error(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', url)
    with pytest.raises(EnvError, match='OP_STORAGE_URL'):
        store_s3_settings()


def test_a_url_that_is_neither_file_nor_s3_is_a_named_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 'ftp://bucket')
    with pytest.raises(EnvError, match='OP_STORAGE_URL'):
        store_local_dir()


def test_both_credential_files_are_read_and_never_printed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / 'id').write_text('AKIAEXAMPLE\n')
    (tmp_path / 'secret').write_text('s3cr3t-value\n')
    monkeypatch.setenv('OP_STORAGE_S3_ACCESS_KEY_ID_FILE', str(tmp_path / 'id'))
    monkeypatch.setenv('OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE', str(tmp_path / 'secret'))
    settings = store_s3_settings()
    assert (settings.access_key_id, settings.secret_access_key) == ('AKIAEXAMPLE', 's3cr3t-value')
    assert 's3cr3t-value' not in repr(settings)


def test_one_credential_file_alone_is_a_named_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / 'id').write_text('AKIAEXAMPLE')
    monkeypatch.setenv('OP_STORAGE_S3_ACCESS_KEY_ID_FILE', str(tmp_path / 'id'))
    with pytest.raises(EnvError, match='OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE') as caught:
        store_s3_settings()
    assert 'AKIAEXAMPLE' not in str(caught.value)


def test_empty_credential_variables_mean_the_default_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_STORAGE_S3_ACCESS_KEY_ID_FILE', '')
    monkeypatch.setenv('OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE', '')
    assert store_s3_settings().access_key_id is None


def test_two_empty_credential_files_mean_the_default_chain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # an install with no keys writes both files empty (cards BK1/BK5a: then the standard chain, an
    # instance role); the Rust store already reads them so, and the API must start beside it
    (tmp_path / 'id').write_text('')
    (tmp_path / 'secret').write_text('\n')
    monkeypatch.setenv('OP_STORAGE_S3_ACCESS_KEY_ID_FILE', str(tmp_path / 'id'))
    monkeypatch.setenv('OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE', str(tmp_path / 'secret'))
    settings = store_s3_settings()
    assert (settings.access_key_id, settings.secret_access_key) == (None, None)


def test_an_empty_or_missing_credential_file_is_a_named_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / 'id').write_text('')
    (tmp_path / 'secret').write_text('x')
    monkeypatch.setenv('OP_STORAGE_S3_ACCESS_KEY_ID_FILE', str(tmp_path / 'id'))
    monkeypatch.setenv('OP_STORAGE_S3_SECRET_ACCESS_KEY_FILE', str(tmp_path / 'secret'))
    with pytest.raises(EnvError, match='OP_STORAGE_S3_ACCESS_KEY_ID_FILE'):
        store_s3_settings()
    monkeypatch.setenv('OP_STORAGE_S3_ACCESS_KEY_ID_FILE', str(tmp_path / 'absent'))
    with pytest.raises(EnvError, match='OP_STORAGE_S3_ACCESS_KEY_ID_FILE'):
        store_s3_settings()


def test_the_scratch_root_is_required_with_a_bucket_and_must_be_absolute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('OP_STORAGE_SCRATCH_ROOT')
    with pytest.raises(EnvError, match='OP_STORAGE_SCRATCH_ROOT'):
        scratch_root()
    with pytest.raises(EnvError, match='OP_STORAGE_SCRATCH_ROOT'):
        store_s3_settings()
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', 'relative/dir')
    with pytest.raises(EnvError, match='absolute'):
        scratch_root()


def test_a_blank_region_follows_the_aws_variables_like_the_rust_front(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config.storage import s3_region

    for name in ('OP_STORAGE_S3_REGION', 'AWS_REGION', 'AWS_DEFAULT_REGION'):
        monkeypatch.delenv(name, raising=False)
    assert s3_region() == 'us-east-1'
    monkeypatch.setenv('AWS_DEFAULT_REGION', 'ap-south-1')
    assert s3_region() == 'ap-south-1'
    monkeypatch.setenv('AWS_REGION', 'eu-central-1')
    assert s3_region() == 'eu-central-1'
    monkeypatch.setenv('OP_STORAGE_S3_REGION', 'eu-west-1')
    assert s3_region() == 'eu-west-1'
