"""Modules reach a derived file by key: none builds a path from ``export_root`` or takes a local path itself."""

from __future__ import annotations

import re
from pathlib import Path


SRC = Path(__file__).parents[2] / 'src'

PATTERNS = {
    'local_path': re.compile(r'\.local_path\('),
    'export_root_join': re.compile(r'export_root /'),
}
RMTREE = re.compile(r'shutil\.rmtree\(')
EXPORT_ROOT = re.compile(r'export_root')

# Prefix -> why it may. A prefix ending in '/' covers a folder.
ALLOWED = {
    'clients/storage/': 'the store itself',
    'config/projects.py': 'builds export_root from the project key',
    'services/training/job_manifest.py': 'the trainer side-car serves a run artifact itself and cannot take a key',
    'services/projects/delete_paths.py': 'project delete removes the folders it has checked',
    'services/curation/derived_files.py': 'served_file: the one function that hands the picture routes a local path',
}


def _allowed(rel: str) -> bool:
    return any(rel.startswith(a) if a.endswith('/') else rel == a for a in ALLOWED)


def _offences() -> list[str]:
    found = []
    for path in sorted(SRC.rglob('*.py')):
        rel = path.relative_to(SRC).as_posix()
        if _allowed(rel):
            continue
        text = path.read_text(encoding='utf-8')
        found += [f'{rel}: {name}' for name, pattern in PATTERNS.items() if pattern.search(text)]
        if RMTREE.search(text) and EXPORT_ROOT.search(text):
            found.append(f'{rel}: rmtree in a module that names export_root')
    return found


def test_no_module_builds_a_derived_file_path_itself() -> None:
    assert _offences() == []


# Callers of the two helpers that still work on absolute paths (``resolve_safe_path``,
# ``resolve_crop_root``). None is in lane FS-b's area; no lane that moves them to keys is named in
# the chapter 2 cards yet (coordinator note of 19 November). The baseline only shrinks.
ABSOLUTE_PATH_HELPER_BASELINE = {
    'routers/curation/config_test.py',
    'routers/curation/images.py',
    'services/curation/image_serving.py',
    'services/curation/probe_predictions.py',
    'services/curation/semantic_search_image.py',
}
ABSOLUTE_PATH_HELPERS = re.compile(r'\b(?:resolve_safe_path|resolve_crop_root)\b')


def test_absolute_path_helper_callers_only_shrink() -> None:
    users = {
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob('*.py')
        if ABSOLUTE_PATH_HELPERS.search(path.read_text(encoding='utf-8'))
    }
    assert users <= ABSOLUTE_PATH_HELPER_BASELINE, 'a new caller of an absolute-path helper'
