"""The installer's Cropwright health step asks routes that answer without a sign-in.

Since the accounts chapter every /curation route but the public ones answers 401 `not_signed_in`
(src/domain/access.py PUBLIC_ROUTES), so `/curation/health` through the proxy failed a healthy stack.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path

LIB = 'scripts/lib/cropwright_access.sh'


def test_the_cropwright_check_passes_when_only_the_public_routes_answer(
    tmp_path: Path, bash
) -> None:
    out = bash(
        f'source {LIB}; OP_CROPWRIGHT_PORT=5185; OP_PROJECT=p; fails=(); '
        # 200 for the nginx constant, the page and the public sign-in status; 401 for anything else
        'wait_http() { case "$1" in */nginx-health|*:5185/|*/curation/auth/status) return 0;; *) return 1;; esac; }; '
        'verify_cropwright 127.0.0.1; echo "fails=${#fails[@]}"; printf "%s\\n" "${fails[@]}"'
    ).stdout
    assert 'fails=0' in out, out
