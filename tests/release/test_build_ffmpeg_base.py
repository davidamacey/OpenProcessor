"""build_ffmpeg_base.sh: the recipe of the local ffmpeg image the root Dockerfile reads.

The build itself takes about two hours and runs once per host (the gate's image step proves its
output with tests/docker/test_render_image_licence.py). Offline these tests pin what must stay
true: the source is pinned by commit, the fdk-aac step is the one removed, an existing image is
left alone, and the Dockerfile, the script and the Makefile name the same image.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / 'scripts' / 'release' / 'build_ffmpeg_base.sh'
DOCKERFILE = REPO_ROOT / 'Dockerfile'


def _script_text() -> str:
    return SCRIPT.read_text(encoding='utf-8')


def test_the_script_is_executable_and_prints_its_usage() -> None:
    assert os.access(SCRIPT, os.X_OK)
    done = subprocess.run(
        ['bash', str(SCRIPT), '--help'], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0
    assert 'libfdk-aac' in done.stdout


def test_the_source_is_pinned_by_tag_and_full_commit_and_the_fdk_script_is_the_one_removed() -> (
    None
):
    text = _script_text()
    assert re.search(r'^TAG="v8\.1\.3-2"$', text, re.M)
    assert re.search(r'^COMMIT="[0-9a-f]{40}"$', text, re.M)
    assert re.search(r'^GPL_SHA256="[0-9a-f]{64}"$', text, re.M)
    assert 'STRIPPED_SCRIPT="builder/scripts.d/50-fdk-aac-stripped.sh"' in text
    assert '--enable-nonfree' not in text.replace("'fdk|nonfree'", '')


def test_an_existing_image_is_left_alone(tmp_path: Path) -> None:
    fake = tmp_path / 'docker'
    fake.write_text('#!/bin/bash\necho "$*" >> "$FAKE_DOCKER_LOG"\nexit 0\n')
    fake.chmod(0o755)
    log = tmp_path / 'calls.log'
    env = {**os.environ, 'DOCKER_BIN': str(fake), 'FAKE_DOCKER_LOG': str(log)}
    env['OP_FFMPEG_BUILD_DIR'] = str(tmp_path / 'work')
    done = subprocess.run(
        ['bash', str(SCRIPT)], env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert log.read_text().splitlines() == [
        'image inspect op-local/ffmpeg-base:8.1.3-2-nofdk-probe'
    ], 'no clone, no build'
    assert not (tmp_path / 'work').exists()


def test_the_image_keeps_ffprobe_beside_ffmpeg() -> None:
    """The video burn-in (plan 15 section 4.11) runs ffprobe from the same pinned build."""
    text = _script_text()
    assert 'for tool in ffmpeg ffprobe; do' in text
    assert 'COPY ffprobe /ffprobe' in text
    assert '"$pkg/ffprobe" -hide_banner -version' in text


def test_the_dockerfile_default_is_the_image_the_script_builds() -> None:
    default = re.search(r'^ARG FFMPEG_BASE_IMAGE=(\S+)$', DOCKERFILE.read_text(), re.M)
    assert default
    text = _script_text()
    (version,) = re.findall(r'^VERSION="([^"]+)"$', text, re.M)
    (tag,) = re.findall(r'^IMAGE="\$\{FFMPEG_BASE_IMAGE:-(.+)\}"$', text, re.M)
    assert tag.replace('${VERSION}', version) == default.group(1)


def test_the_makefile_builds_the_base_before_any_local_image_build() -> None:
    makefile = (REPO_ROOT / 'Makefile').read_text(encoding='utf-8')
    for target in ('build', 'dev-up', 'dev-monitoring-up'):
        assert re.search(rf'^{target}:[^#\n]*\bffmpeg-base\b', makefile, re.M), target
