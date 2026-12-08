"""Response headers for a file the user supplied, sent as it is.

A stored SVG (and any file a browser could take for a page) opened directly runs its script in the
API's origin: a stored cross-site script. OWASP's File Upload Cheat Sheet and its Content Security
Policy Cheat Sheet give the defence this module holds: ``X-Content-Type-Options: nosniff`` so the
browser trusts the declared type only, and a policy that allows no source, no script and no frame
(``default-src 'none'``), keeps inline styles so an SVG still draws, and sandboxes the document.
"""

from __future__ import annotations

from typing import Final


UNTRUSTED_FILE_HEADERS: Final[dict[str, str]] = {
    'X-Content-Type-Options': 'nosniff',
    'Content-Security-Policy': "default-src 'none'; style-src 'unsafe-inline'; sandbox",
}
"""Add these to every response that sends a user's file (an original read in place, a member file)."""
