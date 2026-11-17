"""Photo bytes and picture libraries stay out of new code; the two lists below only shrink.

Scan 1 finds the modules that read a file's bytes, hash bytes or take an uploaded file; scan 2 finds
the modules that import a picture library (``src/`` and ``scripts/curation/``). Each module found is
listed with its reason, one per line, sorted by path. A module that matches and is not listed fails,
and so does a listed module that no longer matches, so a lane that cleans a module removes its line.

A reason is one of ``CLOSED_REASONS``, ``deleted_by:<lane>``, or while stage D of chapter 1 is not
done ``temporary:<why>:<lane>``, where ``<lane>`` is the lane that removes the entry. The chapter
gate sets ``GUARD_FINAL=1``: then any ``temporary:`` entry fails.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

ROOT = Path(__file__).resolve().parents[1]
SCANNED = ('src', 'scripts/curation')

BYTE_READERS = re.compile(r'\.read_bytes\(|\bcontent_imohash\(|\bcontent_sha256\(|\bUploadFile\b')
PICTURE_LIBRARIES = re.compile(r'from PIL|import PIL|import cv2|from cv2')

CLOSED_REASONS = frozenset(
    {
        'client_bytes',  # receives a client's bytes and passes them on without decoding them
        'not_a_picture_upload',  # model weights or a dataset archive
        'sidecar',  # runs only inside a model side-car image
        'export_metadata_writer',  # the ExifTool writer of export copies; no pixel is read
        'judge_sheet',  # pastes already-cut crops into one numbered sheet for the VLM judge
        'not_a_picture_read',  # a label file, a manifest, run files for a hash
        'test_fixture_maker',  # draws test pictures for the live harness
    }
)
#: What a temporary entry is for (the stage B reasons of the interface file, section 6.1).
TEMPORARY_WHY = frozenset(
    {
        'host_stage',  # the host stage for projects with a second detector, and its helpers
        'dataset_import',
        'reprocess',  # the re-embed and re-detect passes
        'inference',  # an inference route's model client or helper
        'core_ingest',  # the core API's own ingest and its content key
        'engine_crop',  # a crop file written from the engine's answer
        'read_time',  # read-time picture code: thumbnails, crops, region stage, VLM crops
        'public_upload',  # the public byte-upload route (lane B4 deletes it)
    }
)
#: Lanes that remove an entry: the lanes of the interface file that edit this file.
LANES = frozenset(
    {'B4', 'D2', 'D3', 'D3b', 'D3d', 'D4a', 'D4b', 'D4c', 'D4d', 'D6', 'D7b', 'D9', 'D10'}
)

# fmt: off
BYTE_READER_MODULES: dict[str, str] = {
    'scripts/curation/bakeoff/freeze.py': 'sidecar',
    'scripts/curation/ingest_upload.py': 'client_bytes',
    'src/core/upload_limits.py': 'client_bytes',
    'src/routers/analyze.py': 'client_bytes',
    'src/routers/curation/datasets.py': 'not_a_picture_upload',
    'src/routers/curation/ingest_upload.py': 'temporary:public_upload:B4',
    'src/routers/curation/search_image.py': 'client_bytes',
    'src/routers/detect.py': 'client_bytes',
    'src/routers/embed.py': 'client_bytes',
    'src/routers/faces.py': 'client_bytes',
    'src/routers/ingest/batch.py': 'client_bytes',
    'src/routers/ingest/single.py': 'client_bytes',
    'src/routers/models.py': 'client_bytes',
    'src/routers/models_export.py': 'not_a_picture_upload',
    'src/routers/ocr.py': 'client_bytes',
    'src/routers/search/face.py': 'client_bytes',
    'src/routers/search/image_text.py': 'client_bytes',
    'src/routers/search/objects.py': 'client_bytes',
    'src/services/curation/capture_read.py': 'temporary:host_stage:D9',
    'src/services/curation/crop_bytes.py': 'temporary:read_time:D4b',
    'src/services/curation/dataset_import/chunk.py': 'temporary:dataset_import:D6',
    'src/services/curation/dataset_import/image_load.py': 'temporary:dataset_import:D6',
    'src/services/curation/export_support.py': 'temporary:read_time:D4c',
    'src/services/curation/image_serving.py': 'temporary:public_upload:B4',
    'src/services/curation/ingest_helpers.py': 'temporary:host_stage:D7b',
    'src/services/curation/reprocess_embed.py': 'temporary:reprocess:D7b',
    'src/services/curation/upload_ingest.py': 'temporary:public_upload:B4',
    'src/services/near_duplicates/content_key.py': 'temporary:core_ingest:D3d',
    'src/services/training/preflight_scan.py': 'not_a_picture_read',
    'src/services/upgrade/from_060/export.py': 'deleted_by:ch2-P1',
    'src/services/upgrade/from_060/rollback.py': 'deleted_by:ch2-P1',
    'src/services/visual_search/directory_ingest.py': 'temporary:core_ingest:D3d',
    'src/services/visual_search/ingest_single.py': 'temporary:core_ingest:D3d',
    'src/utils/file_read.py': 'temporary:public_upload:B4',
}

PICTURE_LIBRARY_MODULES: dict[str, str] = {
    'scripts/curation/bakeoff/backends/coreml.py': 'sidecar',
    'scripts/curation/bakeoff/backends/yolo_post.py': 'sidecar',
    'scripts/curation/bakeoff/dataset.py': 'sidecar',
    'scripts/curation/bakeoff/datasets.py': 'sidecar',
    'scripts/curation/bakeoff/quantize.py': 'sidecar',
    'scripts/curation/bakeoff/run.py': 'sidecar',
    'scripts/curation/bakeoff/sample.py': 'sidecar',
    'scripts/curation/bakeoff/throughput.py': 'sidecar',
    'scripts/curation/seed_live_harness.py': 'test_fixture_maker',
    'scripts/curation/worker/cascade.py': 'temporary:read_time:D4a',
    'scripts/curation/worker/region_text_stage.py': 'temporary:read_time:D4a',
    'src/clients/fast_face_client.py': 'temporary:inference:D3b',
    'src/clients/pe_encoder.py': 'temporary:host_stage:D7b',
    'src/clients/triton_client.py': 'temporary:inference:D3b',
    'src/clients/triton_ocr.py': 'temporary:inference:D4a',
    'src/clients/triton_preprocess.py': 'temporary:inference:D3b',
    'src/services/curation/assist/box_attributes.py': 'temporary:read_time:D4c',
    'src/services/curation/assist/verify.py': 'temporary:read_time:D4c',
    'src/services/curation/bulk_ingest/preflight.py': 'temporary:read_time:D4c',
    'src/services/curation/crop_bytes.py': 'temporary:read_time:D4b',
    'src/services/curation/crop_preview.py': 'temporary:read_time:D2',
    'src/services/curation/dataset_import/proposals.py': 'temporary:dataset_import:D6',
    'src/services/curation/dataset_import/scan.py': 'temporary:dataset_import:D6',
    'src/services/curation/export_support.py': 'temporary:read_time:D4c',
    'src/services/curation/image_detail.py': 'temporary:read_time:D4c',
    'src/services/curation/image_serving.py': 'temporary:read_time:D4b',
    'src/services/curation/ingest_detect.py': 'temporary:host_stage:D7b',
    'src/services/curation/ingest_index.py': 'temporary:host_stage:D7b',
    'src/services/curation/ingest_items.py': 'temporary:host_stage:D7b',
    'src/services/curation/open_vocab_run.py': 'temporary:read_time:D4c',
    'src/services/curation/open_vocab_test_run.py': 'temporary:read_time:D4c',
    'src/services/curation/probe_models.py': 'temporary:read_time:D4c',
    'src/services/curation/probe_predictions.py': 'temporary:read_time:D4c',
    'src/services/curation/reprocess_embed.py': 'temporary:reprocess:D7b',
    'src/services/curation/semantic_search_image.py': 'temporary:inference:D3',
    'src/services/curation/source_image_cache.py': 'temporary:read_time:D4b',
    'src/services/curation/vlm_class_batch.py': 'temporary:read_time:D4c',
    'src/services/detection/cascade_detect/ocr_recognizer.py': 'temporary:read_time:D4a',
    'src/services/detection/cascade_detect/preprocess.py': 'temporary:read_time:D4a',
    'src/services/detection/crop_quality.py': 'temporary:read_time:D4a',
    'src/services/detection/crop_sizing.py': 'temporary:read_time:D4a',
    'src/services/detection/geometry.py': 'temporary:read_time:D4a',
    'src/services/labeling/contact_sheet.py': 'judge_sheet',
    'src/services/labeling/region_overlay.py': 'judge_sheet',
    'src/services/labeling/vlm_endpoint_probe.py': 'judge_sheet',
    'src/services/visual_search/batch_documents.py': 'temporary:inference:D3',
    'src/utils/affine.py': 'temporary:inference:D3b',
    'src/utils/cpu_pool.py': 'temporary:host_stage:D7b',
    'src/utils/cpu_preprocess.py': 'temporary:inference:D3b',
    'src/utils/face_align.py': 'temporary:inference:D3b',
    'src/utils/icc_srgb.py': 'temporary:read_time:D4b',
    'src/utils/image_decode.py': 'temporary:read_time:D4b',
    'src/utils/image_processing.py': 'temporary:read_time:D4b',
    'src/utils/pe_preprocess.py': 'temporary:read_time:D4b',
    'src/utils/scrfd_decode.py': 'temporary:inference:D3b',
}
# fmt: on


def modules_matching(root: Path, pattern: re.Pattern[str]) -> set[str]:
    """Repo-relative paths of the ``.py`` files under the scanned folders that match ``pattern``."""
    found: set[str] = set()
    for folder in SCANNED:
        for path in sorted((root / folder).rglob('*.py')):
            if pattern.search(path.read_text(encoding='utf-8')):
                found.add(path.relative_to(root).as_posix())
    return found


def reason_problem(reason: str) -> str | None:
    """Why ``reason`` is not allowed, or ``None`` when it is."""
    if reason in CLOSED_REASONS:
        return None
    kind, _, rest = reason.partition(':')
    if kind == 'deleted_by' and rest:
        return None
    if kind == 'temporary':
        why, _, lane = rest.partition(':')
        if why in TEMPORARY_WHY and lane in LANES:
            return None
    return f'reason {reason!r} is not a closed reason, deleted_by:<lane> or temporary:<why>:<lane>'


def problems(found: Iterable[str], listed: Mapping[str, str]) -> list[str]:
    """Everything wrong between what the scan found and what the list says."""
    found_set = set(found)
    out = [
        f'{m}: matches the scan and is not listed (give it a reason)'
        for m in sorted(found_set - listed.keys())
    ]
    out += [
        f'{m}: listed but no longer matches: remove the line'
        for m in sorted(listed.keys() - found_set)
    ]
    out += [f'{m}: {p}' for m, r in listed.items() if (p := reason_problem(r))]
    if list(listed) != sorted(listed):
        out.append('the list is not sorted by path')
    return out


def test_byte_readers_are_listed_with_a_reason() -> None:
    assert problems(modules_matching(ROOT, BYTE_READERS), BYTE_READER_MODULES) == []


def test_picture_libraries_are_listed_with_a_reason() -> None:
    assert problems(modules_matching(ROOT, PICTURE_LIBRARIES), PICTURE_LIBRARY_MODULES) == []


@pytest.mark.skipif(
    os.environ.get('GUARD_FINAL') != '1', reason='the chapter gate sets GUARD_FINAL=1'
)
def test_no_temporary_entry_is_left_at_the_end_of_the_chapter() -> None:
    left = [
        m
        for listed in (BYTE_READER_MODULES, PICTURE_LIBRARY_MODULES)
        for m, r in listed.items()
        if r.startswith('temporary:')
    ]
    assert left == []


def _tree(root: Path, files: Mapping[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')


def test_a_new_byte_reader_fails(tmp_path: Path) -> None:
    _tree(
        tmp_path,
        {'src/new_module.py': 'data = path.read_bytes()\n', 'scripts/curation/x.py': 'x = 1\n'},
    )
    found = modules_matching(tmp_path, BYTE_READERS)
    assert found == {'src/new_module.py'}
    assert 'src/new_module.py: matches the scan and is not listed' in problems(found, {})[0]


@pytest.mark.parametrize(
    'line',
    [
        'h = content_imohash(b)',
        'h = content_sha256(b)',
        'def f(upload: UploadFile): ...',
        'p.read_bytes()',
    ],
)
def test_each_byte_reader_pattern_matches(tmp_path: Path, line: str) -> None:
    _tree(tmp_path, {'scripts/curation/m.py': line + '\n'})
    assert modules_matching(tmp_path, BYTE_READERS) == {'scripts/curation/m.py'}


def test_set_content_sha256_is_no_hit(tmp_path: Path) -> None:
    _tree(tmp_path, {'src/m.py': 'row.set_content_sha256(value)\nrow.content_sha256 = value\n'})
    assert modules_matching(tmp_path, BYTE_READERS) == set()


@pytest.mark.parametrize(
    'line', ['from PIL import Image', 'import PIL', 'import cv2', 'from cv2 import imdecode']
)
def test_a_new_picture_import_fails(tmp_path: Path, line: str) -> None:
    _tree(tmp_path, {'src/pictures.py': line + '\n'})
    found = modules_matching(tmp_path, PICTURE_LIBRARIES)
    assert found == {'src/pictures.py'}
    assert problems(found, {})


def test_a_stale_entry_fails() -> None:
    assert problems(set(), {'src/gone.py': 'client_bytes'}) == [
        'src/gone.py: listed but no longer matches: remove the line'
    ]


@pytest.mark.parametrize(
    'reason',
    [
        'because',
        '',
        'temporary:read_time',
        'temporary:read_time:D99',
        'temporary:whatever:D4a',
        'deleted_by:',
        'Client_bytes',
    ],
)
def test_a_reason_outside_the_closed_list_fails(reason: str) -> None:
    assert reason_problem(reason) is not None
    assert problems({'src/a.py'}, {'src/a.py': reason})


@pytest.mark.parametrize(
    'reason',
    ['client_bytes', 'deleted_by:ch2-P1', 'temporary:read_time:D4a', 'judge_sheet'],
)
def test_the_allowed_reasons_pass(reason: str) -> None:
    assert reason_problem(reason) is None


def test_an_unsorted_list_fails() -> None:
    listed = {'src/b.py': 'client_bytes', 'src/a.py': 'client_bytes'}
    assert 'the list is not sorted by path' in problems(listed, listed)
