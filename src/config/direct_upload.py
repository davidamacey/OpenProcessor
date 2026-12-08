"""Direct upload into the store's bucket: the switch, the address the browser signs for, the size cap.

Off unless ``OP_UPLOAD_DIRECT`` is true and ``OP_STORAGE_URL`` is a bucket; with local folders the
upload route is unchanged. ``OP_S3_MAX_OBJECT_MB`` is the same setting the Rust front's ``land``
reads, with the same default: this is the one place Python parses it.
"""

from __future__ import annotations

from src.config.env import EnvError, env_bool, env_int, env_optional_str
from src.config.storage import S3_ALLOW_HTTP_VAR, S3_ENDPOINT_VAR, STORAGE_URL_VAR, store_is_bucket


UPLOAD_DIRECT_VAR = 'OP_UPLOAD_DIRECT'
PUBLIC_ENDPOINT_VAR = 'OP_STORAGE_S3_PUBLIC_ENDPOINT'
MAX_OBJECT_MB_VAR = 'OP_S3_MAX_OBJECT_MB'
DEFAULT_MAX_OBJECT_MB = 256
MIB = 1024 * 1024
# A file above this goes up as a multipart upload; at or below it, as one presigned POST.
POST_MAX_BYTES = 64 * MIB
PART_BYTES = 16 * MIB
# S3 takes at most 10,000 parts per upload (multipart upload limits).
MAX_PARTS = 10_000


def direct_upload_requested() -> bool:
    """``OP_UPLOAD_DIRECT`` as set (default false); a malformed value raises :class:`EnvError`."""
    return env_bool(UPLOAD_DIRECT_VAR)


def direct_upload_enabled() -> bool:
    """Whether the sign route signs: the switch is on and the store is a bucket."""
    return direct_upload_requested() and store_is_bucket()


def max_object_bytes() -> int:
    """The largest file a direct upload may send, in bytes (``OP_S3_MAX_OBJECT_MB``, default 256).

    Raises :class:`EnvError` for a value that is not a whole number from 1 to the most that
    ``MAX_PARTS`` parts of ``PART_BYTES`` hold.
    """
    mb = env_int(
        MAX_OBJECT_MB_VAR, DEFAULT_MAX_OBJECT_MB, minimum=1, maximum=MAX_PARTS * PART_BYTES // MIB
    )
    return mb * MIB


def public_endpoint(store_endpoint: str | None) -> str | None:
    """The S3 address the browser reaches (``OP_STORAGE_S3_PUBLIC_ENDPOINT``), default the store's
    own endpoint (``None``: Amazon S3).

    Raises :class:`EnvError` for a value that is not an http(s) URL, and for plain ``http://``
    without ``OP_STORAGE_S3_ALLOW_HTTP``, as for the store's endpoint.
    """
    value = env_optional_str(PUBLIC_ENDPOINT_VAR)
    if value is None:
        return store_endpoint
    if not value.startswith(('https://', 'http://')):
        raise EnvError(PUBLIC_ENDPOINT_VAR, value, 'expected an http(s):// URL')
    if value.startswith('http://') and not env_bool(S3_ALLOW_HTTP_VAR):
        raise EnvError(
            PUBLIC_ENDPOINT_VAR,
            value,
            f'plain http needs {S3_ALLOW_HTTP_VAR}=true (local test servers)',
        )
    return value


def check_direct_upload_config() -> None:
    """Stop the start on a direct-upload setting that cannot work: the switch on with a store that
    is not a bucket, or a malformed size cap or public endpoint while it is on.

    Raises :class:`EnvError` naming the setting.
    """
    if not direct_upload_requested():
        return
    if not store_is_bucket():
        raise EnvError(
            UPLOAD_DIRECT_VAR,
            'true',
            f'direct upload needs a bucket store ({STORAGE_URL_VAR}=s3://bucket)',
        )
    max_object_bytes()
    public_endpoint(env_optional_str(S3_ENDPOINT_VAR))
