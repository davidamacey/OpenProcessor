"""Which POSTs the live read-only tier may send: those the generated contract marks read-only.

``contracts/openapi/curation.json`` carries ``x-op-read-only: true`` on a POST operation that
reads and writes nothing (a preview, a preflight; set by the backend with ``openapi_extra``). The
live tier's guard allows GET and HEAD, and a POST whose path matches one of these patterns;
everything else is blocked.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


CONTRACT = Path(__file__).resolve().parents[3] / 'contracts' / 'openapi' / 'curation.json'

# HEAD is as read-only as GET; the app never sends it today.
_SAFE_METHODS = frozenset({'GET', 'HEAD'})
_TEMPLATE_VARIABLE = re.compile(r'\{[^}/]+\}')


# The one write a screen makes on its own when a person opens it: a video page asks the server to
# prepare the remux or transcode its browser needs (a derived cache file; no library data changes).
# The headless Chromium of the tests plays neither H.264 nor AAC, so every video asks. It is
# never allowed by default: a test that opens a video page names it (`GuardedPage.allow_posts`).
PLAYBACK_START = re.compile(r'/curation/projects/[^/]+/library/videos/[^/]+/playback')


def _path_pattern(template: str) -> re.Pattern[str]:
    """``/curation/projects/{project}/x`` as a regex: a variable is one path segment."""
    parts = _TEMPLATE_VARIABLE.split(template)
    return re.compile('[^/]+'.join(re.escape(p) for p in parts))


def load_read_only_post_patterns(spec: dict[str, Any] | None = None) -> list[re.Pattern[str]]:
    """One pattern per path whose POST operation has ``x-op-read-only: true``."""
    paths = (spec if spec is not None else json.loads(CONTRACT.read_text()))['paths']
    return [
        _path_pattern(path)
        for path, operations in paths.items()
        if operations.get('post', {}).get('x-op-read-only') is True
    ]


def is_allowed_request(method: str, path: str, patterns: list[re.Pattern[str]]) -> bool:
    if method in _SAFE_METHODS:
        return True
    return method == 'POST' and any(p.fullmatch(path) for p in patterns)
