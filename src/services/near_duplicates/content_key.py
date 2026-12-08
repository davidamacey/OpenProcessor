"""The id a new photo derives from its content: the ``imohash``, or the SHA-256 after a collision.

``imohash`` (py-imohash: 16 KiB samples of the start, middle and end plus the size) is cheap and
is the key of every image. It is not a content identity (its README says not to use it for file
verification), so a second file that lands on a stored ``imohash`` is compared by SHA-256 (the
front computed it); when no SHA-256 is equal the file is a new image whose id derives from its
SHA-256 and ``op_exact_key_imohash_collisions_total`` counts each one stored. The comparison and
the locks that make it race-free are the photo table's unique key and
:func:`src.db.repos.photos.lock_imohashes`.
"""

from __future__ import annotations

import hashlib

from prometheus_client import Counter


IMOHASH_COLLISIONS = Counter(
    'op_exact_key_imohash_collisions_total',
    'Files whose imohash matched a stored image but whose SHA-256 did not (both are kept).',
)


def content_image_id(key: str) -> str:
    """``sha256(key)[:32]``: the image id every ingest path derives. It names the content at first ingest, not the
    path, so a second ``create`` under the same id is a duplicate when copies race (#358). The id stays the photo's
    when a folder file is edited in place; the content is ``content_sha256``."""
    return hashlib.sha256(key.encode()).hexdigest()[:32]
