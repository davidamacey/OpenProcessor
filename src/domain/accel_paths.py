"""The internal nginx path of a stored file, for the ``X-Accel-Redirect`` answer of a video route.

Cropwright's nginx mounts the store and the main source folder read-only and serves them from two
``internal`` locations (``frontend/nginx.conf``); the API only names the file. The path is built from a
storage key and nothing else: :func:`src.domain.storage_keys.parse_key` refuses ``..``, empty parts,
backslashes and NUL, and every part is percent-encoded, so nginx decodes it back to the same single
path segment (nginx rejects a decoded ``..`` too, ``ngx_http_parse_unsafe_uri``).

Only two areas are mounted into nginx: the ``store`` root (``/data/store``) and the main source folder
(``source/source_root/...``, ``/data/source``). A key under any other root (a source path alias, a dataset
copy under ``project_state``, models) has no internal path and is streamed by the API as before. With a
bucket store the ``store`` mount is empty: a ``store`` key has no internal path and the route names it to
the Rust front instead (:func:`src.routers.curation._accel_send.send_stored_file`).
"""

from __future__ import annotations

from typing import Final
from urllib.parse import quote

from src.config.storage import store_is_bucket
from src.domain.storage_keys import STORE_ROOT, parse_key


#: The request header nginx sets on every ``/curation`` request to say it can serve an internal path.
#: nginx clears a client's own value first (``frontend/nginx.conf``).
SUPPORT_HEADER: Final = 'x-accel-support'
#: The one value that means "yes"; ``tests/library/test_accel_nginx_contract.py`` ties it to the conf.
SUPPORT_TOKEN: Final = 'x-accel-redirect'
#: The response header nginx consumes.
REDIRECT_HEADER: Final = 'X-Accel-Redirect'

STORE_PREFIX: Final = '/_op_store/'
SOURCE_PREFIX: Final = '/_op_source/'
# ``cfg.source_root`` is ``source/<this name>/...`` in a key (``src.config.storage.SOURCE_ROOT_NAME``).
_SOURCE_ROOT_PART: Final = 'source_root'


def internal_uri(key: str) -> str | None:
    """The nginx internal path of the file ``key`` names, or ``None`` when no mount of nginx holds it.

    Raises:
        ValueError: ``key`` is not a safe storage key, or names a root and not a file.
    """
    parsed = parse_key(key)
    if not parsed.parts:
        raise ValueError(f'storage key names a root, not a file: {key!r}')
    if parsed.root == STORE_ROOT:
        return None if store_is_bucket() else STORE_PREFIX + _encoded(parsed.parts)
    if parsed.root == 'source' and parsed.parts[0] == _SOURCE_ROOT_PART:
        if len(parsed.parts) < 2:
            raise ValueError(f'storage key names a root, not a file: {key!r}')
        return SOURCE_PREFIX + _encoded(parsed.parts[1:])
    return None


def _encoded(parts: tuple[str, ...]) -> str:
    return '/'.join(quote(part, safe='') for part in parts)
