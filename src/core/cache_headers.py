"""``Cache-Control`` values for answers that need a signed-in session.

A session-gated answer is ``private``: ``public`` would let a shared cache store a response to an authenticated
request (RFC 9111 section 5.2.2.9, https://www.rfc-editor.org/rfc/rfc9111#section-5.2.2.9; MDN, Cache-Control).
"""

from typing import Final


# A url that names its bytes by content: they never change, so a browser keeps them a year (RFC 8246).
KEYED_PRIVATE: Final = 'private, max-age=31536000, immutable'
# A url that does not name its bytes: one hour.
UNKEYED_PRIVATE: Final = 'private, max-age=3600'
