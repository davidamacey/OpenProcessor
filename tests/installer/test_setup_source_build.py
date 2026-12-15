"""The source install's build fallback builds the local ffmpeg image the root Dockerfile takes ffmpeg from."""

from __future__ import annotations

import re
from pathlib import Path


SETUP = Path(__file__).resolve().parents[2] / 'scripts' / 'setup.sh'


def _build_function() -> str:
    text = SETUP.read_text(encoding='utf-8')
    match = re.search(r'^build_docker_images\(\) \{\n(.*?)^\}\n', text, re.S | re.M)
    assert match, 'build_docker_images not found in scripts/setup.sh'
    return match.group(1)


def test_the_build_fallback_builds_the_ffmpeg_base_before_any_service_build() -> None:
    body = _build_function()
    base = body.find('scripts/release/build_ffmpeg_base.sh')
    first_build = body.find('dc build')
    assert base != -1, 'the source build never builds the local ffmpeg base image'
    assert first_build != -1
    assert base < first_build


def test_the_pull_path_does_not_build_the_ffmpeg_base() -> None:
    body = _build_function()
    assert body.find('dc pull') < body.find('scripts/release/build_ffmpeg_base.sh')
    assert body.find('return 0') < body.find('scripts/release/build_ffmpeg_base.sh')
