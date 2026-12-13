"""The writers of a video's redaction boxes are ledger-tracked passes (plan 15 section 4.10).

A byte-range request of a burned video copy checks only that the copy's ledger stamp still equals the video's (Q18).
That is sound only while every writer that can **add** a box the burn-in covers is a pass that moves an
``analysis_ledger`` row: a face on a sampled frame (``faces.video_frame_key``), a vehicle track's per-sample boxes
(``video_object_tracks.sample_boxes``) and a still's boxes (``video_still_boxes``, whose ``region`` rows are the
plates). This guard reads ``src/`` (migrations and models aside) and fails when one of those is written by a module
outside :data:`WRITERS`, or when a repository function that writes them is called from outside :data:`CALLERS`. A new
writer is added here only with the ledger row its pass moves.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


SRC = Path(__file__).resolve().parents[2] / 'src'
SKIP = (SRC / 'db' / 'migrations', SRC / 'db' / 'models')

#: column -> (the write markers of its table, the column's own marker)
TARGETS: dict[str, tuple[re.Pattern[str], re.Pattern[str]]] = {
    'faces.video_frame_key': (
        re.compile(r"ResultWrite\('faces'|insert\(Face\)|upsert_distinct\([^)]*\bFace\b|INSERT INTO faces|UPDATE faces"),
        re.compile(r"'video_frame_key':|video_frame_key=|SET[^']*\bvideo_frame_key\b"),
    ),
    'video_object_tracks.sample_boxes': (
        re.compile(r'insert\(VideoObjectTrack\)|VideoObjectTrack,|INSERT INTO video_object_tracks|UPDATE video_object_tracks'),
        re.compile(r"'sample_boxes':|sample_boxes=|SET[^']*\bsample_boxes\b"),
    ),
    'video_still_boxes': (
        re.compile(r'insert\(VideoStillBox\)|VideoStillBox,|INSERT INTO video_still_boxes'),
        re.compile(r'.'),
    ),
}  # fmt: skip

#: column -> the one module that writes it, and the pass and ledger row behind it.
WRITERS: dict[str, dict[str, str]] = {
    'faces.video_frame_key': {
        'db/repos/video_frames.py': 'the video analysis window (store_window; ledger face_detector)',
    },
    'video_object_tracks.sample_boxes': {
        'db/repos/video_frames.py': 'the video analysis window (store_window; ledger video_objects)',
    },
    'video_still_boxes': {
        'db/repos/video_still_boxes.py': 'the stills of the analysis, its prompt hits and the plates pass',
    },
}

#: a repository function that writes those rows -> the modules allowed to call it (each a ledger-tracked pass).
CALLERS: dict[str, dict[str, str]] = {
    'store_window': {
        'services/library/video/analyse_ports.py': 'the video analysis (ledger face_detector, video_objects)',
    },
    'replace_region_boxes': {
        'services/library/video/video_plates.py': 'the plates on stills (ledger video_object_reads)',
    },
    'replace_still_boxes': {
        'db/repos/video_frames.py': 'inside store_window',
        'services/library/video/prompts_job.py': 'prompt hits on stills (ledger video_prompts); never a plate',
    },
    'store_best_stills': {'db/repos/video_frames.py': 'inside store_window'},
}


def _sources() -> list[Path]:
    return sorted(
        p
        for p in SRC.rglob('*.py')
        if '__pycache__' not in p.parts and not any(p.is_relative_to(s) for s in SKIP)
    )


def _writers(target: str) -> set[str]:
    table, column = TARGETS[target]
    found = set()
    for path in _sources():
        text = path.read_text(encoding='utf-8')
        if table.search(text) and column.search(text):
            found.add(str(path.relative_to(SRC)))
    return found


@pytest.mark.parametrize('target', sorted(TARGETS))
def test_each_redaction_box_column_has_only_its_ledger_tracked_writer(target: str) -> None:
    assert _writers(target) == set(WRITERS[target]), (
        f'a module writes {target} outside the ledger-tracked passes; a burned video copy would miss its boxes '
        'until the next ledger change (plan 15 section 4.10)'
    )


@pytest.mark.parametrize('function', sorted(CALLERS))
def test_the_box_writing_functions_are_called_only_by_their_passes(function: str) -> None:
    call = re.compile(rf'\b{function}\(')
    found = {
        str(p.relative_to(SRC))
        for p in _sources()
        if call.search(p.read_text(encoding='utf-8'))
        and not re.search(rf'^(async )?def {function}\(', p.read_text(encoding='utf-8'), re.M)
    }
    assert found == set(CALLERS[function])
