"""Every Rust service image that reaches a bucket ships the system's root certificates.

The store client of the native crates (`object_store` over reqwest with rustls) loads the system
roots when it is built; a slim Debian base has none, and the client then refuses to build even for a
plain-http endpoint. The chapter 6 gate met it: the frame engine exited at start on a bucket store.
"""

from __future__ import annotations

import re

import pytest

from compose._helpers import REPO_ROOT


# The images whose binaries link op_storage (the store on a bucket): the server and the frame engine.
STORE_IMAGES = ('docker/op-server/Dockerfile', 'docker/frame-engine/Dockerfile')


def _final_stage(text: str) -> str:
    """The text of the last FROM stage (the image that ships)."""
    return re.split(r'^FROM\s', text, flags=re.M)[-1]


@pytest.mark.parametrize('dockerfile', STORE_IMAGES)
def test_the_shipped_stage_installs_ca_certificates(dockerfile: str) -> None:
    final = _final_stage((REPO_ROOT / dockerfile).read_text())
    installs = re.findall(r'apt-get install[^\n]*(?:\\\n[^\n]*)*', final)
    assert any(re.search(r'\bca-certificates\b', line) for line in installs), dockerfile
