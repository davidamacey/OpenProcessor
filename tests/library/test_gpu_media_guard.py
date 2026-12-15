"""The owner rule (5 Dec): video is decoded on NVDEC and encoded on NVENC; the CPU is a recorded fallback.

This guard reads the source of ``src/`` and fails when:

* a CPU video codec name (``libx264``, ``libx265``), an NVENC codec name or a ``-hwaccel`` option is written anywhere
  but ``video/gpu_media.py`` (the one module that decides and records the fallback);
* a module that runs ffmpeg (or ffprobe) is not in :data:`USERS` with what it does to video, so a new ffmpeg caller
  has to be classified here (decodes video on the card, or provably touches no video).

Docs: NVIDIA, "Using FFmpeg with NVIDIA GPU Hardware Acceleration"; FFmpeg "Hardware Acceleration" (NVDEC).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from _scan import parsed, sources, text as source_text


SRC = Path(__file__).resolve().parents[2] / 'src'
SHARED = SRC / 'services/library/video/gpu_media.py'
VIDEO = SRC / 'services/library/video'
RENDER = SRC / 'services/library/render'
BURN = SRC / 'services/privacy/video_burn'

#: A string that is exactly one of these is a hand-written encoder or decode option.
FORBIDDEN_LITERALS = frozenset(
    {
        'libx264',
        'libx265',
        'h264_nvenc',
        'hevc_nvenc',
        'av1_nvenc',
        '-hwaccel',
        '-hwaccel_output_format',
    }
)

#: kind -> the evidence the module must carry for it.
#:   gpu      the module builds its decode through ``gpu_media`` (NVDEC where the card takes the stream)
#:   copy     the video stream is copied (no decode, no encode)
#:   audio    ``-vn``: no video stream is decoded
#:   subtitle only a subtitle stream is mapped (``-map 0:s``)
#:   wrapper  runs an argv another module built
#:   probe    reads streams and packets with ffprobe through the runner's builders; decodes no frame
#:   runner   the runner itself: builds no video argv
USERS: dict[Path, str] = {
    VIDEO / 'transcode.py': 'gpu',
    VIDEO / 'analysis_copy.py': 'gpu',
    VIDEO / 'preview_copy.py': 'wrapper',
    VIDEO / 'clip_job.py': 'gpu',
    VIDEO / 'storyboard_job.py': 'gpu',
    VIDEO / 'encoder_check.py': 'gpu',
    VIDEO / 'remux.py': 'copy',
    VIDEO / 'highlights.py': 'audio',
    VIDEO / 'transcript_job.py': 'audio',
    VIDEO / 'captions_job.py': 'subtitle',
    VIDEO / 'ffmpeg.py': 'runner',
    RENDER / 'render_job.py': 'gpu',
    RENDER / 'ffmpeg_graph.py': 'gpu',
    RENDER / 'beats.py': 'audio',
    BURN / 'run.py': 'gpu',
    BURN / 'probe.py': 'probe',
}
EVIDENCE = {
    'gpu': 'gpu_media',
    'copy': "'copy'",
    'audio': "'-vn'",
    'subtitle': "'0:s",
    'wrapper': 'transcode',
    'probe': 'ffmpeg.probe_',
}
CALLS = re.compile(
    r'input_args\(|concat_input_args\(|ffmpeg\.run\b|ffmpeg\.probe\(|ffmpeg_arguments\(|command_line\('
)


def _sources() -> list[Path]:
    return [p for p in sources(SRC) if '__pycache__' not in p.parts]


def _strings(path: Path) -> list[tuple[int, str]]:
    """The string constants of a module that are not docstrings."""
    tree = parsed(path)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


def test_cpu_codecs_nvenc_names_and_hwaccel_options_are_written_only_in_the_shared_module() -> None:
    found = [
        f'{path.relative_to(SRC)}:{line}: {text!r}'
        for path in _sources()
        if path != SHARED and any(word in source_text(path) for word in FORBIDDEN_LITERALS)
        for line, text in _strings(path)
        if text in FORBIDDEN_LITERALS
    ]
    assert not found, 'build the argument through video/gpu_media.py instead:\n' + '\n'.join(found)


def test_the_shared_module_is_where_the_cpu_encoder_and_the_hwaccel_option_live() -> None:
    names = {text for _, text in _strings(SHARED)}
    assert {'libx264', 'h264_nvenc', '-hwaccel'} <= names


def test_every_module_that_runs_ffmpeg_is_classified() -> None:
    users = {path for path in _sources() if CALLS.search(source_text(path))}
    assert users == set(USERS), (
        f'unclassified ffmpeg callers: {sorted(str(p.relative_to(SRC)) for p in users - set(USERS))}; '
        f'classified but no longer calling: {sorted(str(p.relative_to(SRC)) for p in set(USERS) - users)}'
    )


@pytest.mark.parametrize(
    ('path', 'kind'), sorted((p, k) for p, k in USERS.items() if k != 'runner')
)
def test_each_caller_carries_the_evidence_of_its_kind(path: Path, kind: str) -> None:
    assert EVIDENCE[kind] in source_text(path), (
        f'{path.relative_to(SRC)} is classified {kind!r} but has no {EVIDENCE[kind]!r}'
    )
