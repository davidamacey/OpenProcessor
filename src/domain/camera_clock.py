"""The clock of a camera body: the seconds its photos' times are off (plan 17 section 8).

A body is named by its key: the serial when the file has one, else the make and model. The SQL below is the one
statement of that rule the database indexes (``ix_photo_capture_camera_digest``): a body's photos, its count and its
place in the list all read the digest of this key, so no query scans the table for them and no serial is sent to a
client (the wire names a body by the digest).
"""

from __future__ import annotations

from typing import Final


KEY_SQL: Final = (
    "CASE WHEN camera_serial IS NOT NULL THEN 'serial:' || camera_serial "
    "WHEN camera_model IS NOT NULL THEN 'model:' || coalesce(camera_make, '') || '|' || camera_model END"
)
"""The key of a photo's body over the columns of ``photo_capture``; ``NULL`` for a photo of no known body."""
DIGEST_SQL: Final = f'md5({KEY_SQL})'
"""What the index holds: the digest of the key, in the project's key order."""
PRESENT_SQL: Final = 'camera_serial IS NOT NULL OR camera_model IS NOT NULL'
"""The predicate of the partial index: a photo with a body. A statement that reads the index repeats it."""
