"""The words a person reads are spelt the British way the product already uses ("Favourites",
"Licence", "labelled") and name the things they label "objects": the files that write served sentences, labels and help carry no "labeled",
"unlabeled" or "labeling" in a string a person can read (docstrings and the model prompts are not
read by a person, and an identifier or a wire key keeps its name)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

#: Modules whose strings reach a screen: served sentences, labels, help and job messages.
SERVED_WORDS = (
    'src/services/training/preflight_checks.py',
    'src/services/curation/export_readiness.py',
    'src/services/curation/export_images.py',
    'src/services/curation/training_cohorts.py',
    'src/services/curation/class_sources.py',
    'src/services/curation/dataset_readiness.py',
    'src/services/curation/autolabel/vlm_stage.py',
    'src/services/curation/autolabel/selection.py',
    'src/routers/curation/prompt_packs.py',
    'src/routers/curation/_models_vlm.py',
    'src/routers/curation/_open_vocab_schema.py',
    'src/routers/curation/_region_profile_schema.py',
    'src/services/system_status.py',
)
AMERICAN = re.compile(r'\b(un)?label(ed|ing)\b', re.IGNORECASE)


def _read_by_a_person(tree: ast.AST) -> list[tuple[int, str]]:
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return [
        (n.lineno, n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings
    ]


@pytest.mark.parametrize('path', SERVED_WORDS)
def test_a_served_string_is_spelt_the_british_way(path: str) -> None:
    tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
    found = [
        f'{path}:{line}: {text!r}'
        for line, text in _read_by_a_person(tree)
        if AMERICAN.search(text) and ' ' in text
    ]
    assert not found, found


#: Modules whose served sentences call the things a person labels "objects" ("crop" is the word for
#: a cut-out picture, which these sentences are not about).
SAYS_OBJECTS = (
    'src/services/training/preflight_checks.py',
    'src/services/training/promote_gate.py',
    'src/services/curation/dataset_readiness.py',
    'src/services/curation/workflow_steps.py',
    'src/services/curation/review_tabs.py',
    'src/services/curation/axis_copy.py',
)
CROP = re.compile(r'\bcrops?\b', re.IGNORECASE)


@pytest.mark.parametrize('path', SAYS_OBJECTS)
def test_a_served_sentence_says_objects_not_crops(path: str) -> None:
    tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
    found = [
        f'{path}:{line}: {text!r}'
        for line, text in _read_by_a_person(tree)
        if CROP.search(text) and ' ' in text
    ]
    assert not found, found
