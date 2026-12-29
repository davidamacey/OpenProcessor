"""No code may spell a retired per-box or item-level region wire name.

Every per-box attribute -- geometry, score, detector, source, verdict, text, candidate box,
vector, cluster placement -- lives in the ``region_boxes`` list; the item-level names that used to
hold them (``region_bbox_norm``, ``region_score``, ...) are gone, and so are their mappings and
wire keys. This guard keeps them out of ``src/`` and ``scripts/``: no module spells a retired
wire name in a string -- a whole literal (``'region_bbox_norm'``), a name embedded in a longer
string (a painless script, ``"ctx._source.region_score = 1"``), or one built from constant parts
(``'region_' + 'score'``, an f-string, ``''.join``, ``'%s' % x``).

Not caught, by design: a fully dynamic key (``src.get(prefix + name)``). It reads ``None`` from a
key no writer sets; the guard is a lint, not a seal.

Allowlist (the whole of it, each entry justified, and pinned to the exact
number of occurrences so a new one in the same file fails):

- ``src/services/labeling/region_overlay.py``: ``region_bbox_correct`` /
  ``region_confidence`` / ``region_text`` are the keys of the VLM's JSON
  *reply* -- a fixed protocol the prompt packs ask for -- not storage names.
  It defines them once (``REPLY_*_KEY``); every other module imports them.
- ``src/services/curation/review_sorts.py``: ``region_score`` is the served
  review-sort *id* of ``GET /review/{tab}?sort=``, not a storage name (the
  sort reads ``region_max_score``); the id is spelled once, as
  ``REGION_SCORE_SORT``, which the sort's definition, the default-sort map and
  the queue-only map use.
- ``src/db/repos/item_reads.py``: the same served sort id, as the key of the record's sort table
  (the sort reads ``region_max_score``); the db layer cannot import the service's constant.
- ``src/services/curation/review_listing.py``: ``region_text`` is the item filter's plate-text
  parameter (the same listing filter as ``_crop_params.py``), handed to the filter as its key.
- ``src/services/labeling/vlm_prompts.py``: the default prompt packs spell
  the same three VLM reply keys in their instruction text (any number of
  times -- it is prompt prose); only those three names are exempt there.
- ``src/routers/curation/_crop_params.py``: ``region_text`` is the name of the
  listing's plate-text filter parameter, which matches the
  per-box folded text; four spellings (parameter, two description strings,
  the exclusivity error, the filter-dict key).
- ``src/db/queries/item_filter/boxes.py`` and ``scope.py``: the same filter parameter, in the
  boxes family's fields, its unresolved-filter error and the resolved scope field's docstring.
- ``src/domain/frame_engine_wire.py`` and ``scripts/codegen/frame_engine_plan_cases.py``:
  ``region_detector`` is the key of the frame-engine plan's settings object for the
  ``region`` branch (``INTERFACE.md`` section 8), a wire name of the engine plan and not the
  retired item-level scalar; six spellings in the first file and seven in the second.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from _scan import parsed, sources, text


REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ('src', 'scripts')

# Retired per-box attribute -> the item-level wire/storage name it used to carry.
RETIRED: dict[str, str] = {
    'bbox_norm': 'region_bbox_norm',
    'bbox_frame': 'region_bbox_frame',
    'bbox_correct': 'region_bbox_correct',
    'score': 'region_score',
    'confidence': 'region_confidence',
    'text': 'region_text',
    'text_raw': 'region_text_raw',
    'text_confidence': 'region_text_confidence',
    'text_source': 'region_text_source',
    'text_vlm': 'region_text_vlm',
    'text_ocr': 'region_text_ocr',
    'text_disagreement': 'region_text_disagreement',
    'text_choice': 'region_text_choice',
    'text_vlm_invalid': 'region_text_vlm_invalid',
    'detector': 'region_detector',
    'detector_version': 'region_detector_version',
    'source': 'region_source',
    'candidate_bbox_norm': 'region_candidate_bbox_norm',
    'candidate_score': 'region_candidate_score',
    'candidate_detector': 'region_candidate_detector',
    'candidate_detector_version': 'region_candidate_detector_version',
    'candidate_source': 'region_candidate_source',
    'embedding': 'region_embedding',
    'cluster_id': 'region_cluster_id',
    'cluster_subid': 'region_cluster_subid',
    'cluster_distance': 'region_cluster_distance',
    'bbox_norm_legacy': 'region_bbox_norm_legacy',
    'score_legacy': 'region_score_legacy',
}
RETIRED_WIRE_NAMES = frozenset(RETIRED.values())

_WIRE_NAME_RE = re.compile(
    r'(?<![A-Za-z0-9_])('
    + '|'.join(sorted(RETIRED_WIRE_NAMES, key=len, reverse=True))
    + r')(?![A-Za-z0-9_])'
)

# A dotted import path of a repo module (``src.tasks.region_text``) is not a storage name.
_MODULE_PATH_RE = re.compile(r'(?:src|scripts)(?:\.[A-Za-z_][A-Za-z0-9_]*)+')
# A file of this repository named by its path (``src/domain/region_text.lookalike_key`` in a SQL comment, the file
# ``src/domain/region_text.py``) is no storage name. Only a path that resolves to a file here is dropped, so a made-up
# path around a retired name is still read.
_FILE_PATH_RE = re.compile(r'(?:src|scripts)(?:/[A-Za-z_][A-Za-z0-9_]*)+')


def _without_repo_file_paths(text: str) -> str:
    def drop(match: re.Match[str]) -> str:
        path = REPO_ROOT / match.group(0)
        return (
            '' if path.with_name(path.name + '.py').is_file() or path.is_file() else match.group(0)
        )

    return _FILE_PATH_RE.sub(drop, text)


# path (relative, posix) -> {wire name: the exact number of times it is
# spelled in that file}.
LITERAL_ALLOWLIST: dict[str, dict[str, int]] = {
    'src/services/labeling/region_overlay.py': {
        'region_bbox_correct': 1,
        'region_confidence': 1,
        'region_text': 1,
    },
    'src/services/curation/review_sorts.py': {'region_score': 1},
    'src/db/repos/item_reads.py': {'region_score': 1},
    'src/services/curation/review_listing.py': {'region_text': 1},
    # The `region_text` / `region_text_match` query parameters of the crops
    # listing: filter names that search the per-box `text_fold`,
    # not the retired item-level storage scalar. Pinned to the four spellings.
    'src/routers/curation/_crop_params.py': {'region_text': 4},
    # The boxes filter family answers the listing's `region_text` filter parameter (the same name
    # as `_crop_params.py`): once in its FIELDS, once in the error naming the unresolved filter.
    'src/db/queries/item_filter/boxes.py': {'region_text': 2},
    # The text-on-object evaluation calls the workspace route `POST region_text/reread` (chapter 5 wire,
    # lane W-T): a route segment, not the retired item-level scalar.
    'scripts/bench/library_eval_plate_text.py': {'region_text': 1},
    # The SQL audit's project operator reads `GET region_text/runs`: a route segment, not the retired scalar.
    'scripts/bench/sqlaudit/load/project_operator.py': {'region_text': 1},
    # The text-on-object jobs and routes (chapter 5, lanes PT2 and W-T): the task names
    # `op.region_text.*` (each in its job kind and its queue route) and the route segments
    # `region_text/reread`, `/vote` and `/runs`, not the retired item-level scalar.
    # ... the purge of every stored reading (chapter 5, lane PT3a): `op.region_text.purge`, and the library pass: `op.region_text.library_pass`.
    'src/config/job_kinds/region_text.py': {'region_text': 4},
    'src/config/task_routes/region_text.py': {'region_text': 4},
    # The redaction's list of field names whose values never reach a log line (lane PT3a).
    'src/core/logging.py': {'region_text': 1},
    # The filter fields that hold typed text, left out of an export manifest (lane PT3a, N6).
    'src/domain/item_filter.py': {'region_text': 1},
    'src/routers/curation/plate_text.py': {'region_text': 3},
    'src/services/curation/region_text_reread.py': {'region_text': 1},
    # The scope field that holds that same filter parameter once resolved, named in its docstring.
    'src/db/queries/item_filter/scope.py': {'region_text': 1},
    # The model-choices row id for the profile's detector model (a wire id of
    # `GET /models/choices`, not the retired item-level scalar).
    'src/services/curation/model_choices.py': {'region_detector': 1},
    # The `region_detector` settings object of the engine plan's `region` branch: the
    # engine plan wire and the cases that pin it, not the retired item-level scalar.
    'src/domain/frame_engine_wire.py': {'region_detector': 6},
    'scripts/codegen/frame_engine_plan_cases.py': {'region_detector': 7},
    # The same object, read out of a built plan for the engine's own plate settings.
    'scripts/codegen/vision_spaces.py': {'region_detector': 1},
}
# Files whose prompt prose may repeat the VLM reply keys without a count.
UNCOUNTED_ALLOWLIST: dict[str, frozenset[str]] = {
    'src/services/labeling/vlm_prompts.py': frozenset(
        {'region_bbox_correct', 'region_confidence', 'region_text'}
    ),
}


def _docstring_constants(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                ids.add(id(body[0].value))
    return ids


def _fold_joined(node: ast.JoinedStr) -> str | None:
    parts: list[str] = []
    for part in node.values:
        if isinstance(part, ast.Constant):
            parts.append(str(part.value))
        elif isinstance(part, ast.FormattedValue) and isinstance(part.value, ast.Constant):
            parts.append(str(part.value.value))
        else:
            return None
    return ''.join(parts)


def _fold_binop(node: ast.BinOp) -> str | None:
    left = _folded_str(node.left)
    if left is None:
        return None
    if isinstance(node.op, ast.Add):
        right = _folded_str(node.right)
        return None if right is None else left + right
    if isinstance(node.op, ast.Mod):
        operands = node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
        constants = [o for o in operands if isinstance(o, ast.Constant)]
        if len(constants) == len(operands):
            try:
                return left % tuple(o.value for o in constants)
            except (TypeError, ValueError):
                return None
    return None


def _fold_call(node: ast.Call) -> str | None:
    if not isinstance(node.func, ast.Attribute):
        return None
    receiver = _folded_str(node.func.value)
    if receiver is None:
        return None
    if node.func.attr == 'join' and len(node.args) == 1:
        seq = node.args[0]
        if isinstance(seq, ast.List | ast.Tuple):
            items = [_folded_str(e) for e in seq.elts]
            parts = [i for i in items if i is not None]
            return None if len(parts) != len(items) else receiver.join(parts)
    constants = [a for a in node.args if isinstance(a, ast.Constant)]
    if node.func.attr == 'format' and len(constants) == len(node.args):
        try:
            return receiver.format(*(a.value for a in constants))
        except (IndexError, KeyError, ValueError):
            return None
    return None


def _folded_str(node: ast.AST) -> str | None:
    """The string ``node`` evaluates to when it is built from constants only
    (a literal, ``'a' + 'b'``, an f-string of constants, ``''.join([...])``,
    ``'%s' % 'x'``, ``'{}'.format('x')``); ``None`` otherwise."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        return _fold_joined(node)
    if isinstance(node, ast.BinOp):
        return _fold_binop(node)
    if isinstance(node, ast.Call):
        return _fold_call(node)
    return None


def _string_findings(tree: ast.AST) -> list[tuple[int, str]]:
    """``(line, wire name)`` for every retired wire name spelled in a string
    the module builds or holds (docstrings excluded)."""
    docstrings = _docstring_constants(tree)
    found: list[tuple[int, str]] = []

    def visit(node: ast.AST) -> None:
        if id(node) in docstrings:
            return
        if not isinstance(node, ast.Constant | ast.JoinedStr | ast.BinOp | ast.Call):
            for child in ast.iter_child_nodes(node):
                visit(child)
            return
        folded = _folded_str(node)
        if folded is not None and _MODULE_PATH_RE.fullmatch(folded):
            return
        if folded is not None:
            found.extend(
                (node.lineno, m.group(1))
                for m in _WIRE_NAME_RE.finditer(_without_repo_file_paths(folded))
            )
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return found


def wire_name_counts(text: str) -> dict[str, int]:
    """How many times each retired wire name is spelled in ``text``."""
    counts: dict[str, int] = {}
    for _line, name in _string_findings(ast.parse(text)):
        counts[name] = counts.get(name, 0) + 1
    return counts


def scan_source(text: str, rel_path: str = '<memory>', *, tree: ast.AST | None = None) -> list[str]:
    """Every retired wire name spelled in a string of ``text`` that its file is not allowed (``tree``: its cached parse)."""
    allowed = dict(LITERAL_ALLOWLIST.get(rel_path, {}))
    uncounted = UNCOUNTED_ALLOWLIST.get(rel_path, frozenset())
    found: list[str] = []
    for line, name in _string_findings(tree or ast.parse(text)):
        if name in uncounted:
            continue
        if allowed.get(name, 0) > 0:
            allowed[name] -= 1
            continue
        found.append(f'{rel_path}:{line}: {name!r}')
    return found


def _source_files() -> list[Path]:
    return list(sources(*SCAN_ROOTS))


# ---------------------------------------------------------------------------
# the guard
# ---------------------------------------------------------------------------


def test_no_module_spells_a_retired_region_name() -> None:
    files = _source_files()
    assert len(files) > 300, 'sanity: the scan found no source tree'
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        if 'region' not in text(
            path
        ):  # every retired wire name is spelled 'region_...' (or built from parts that include it)
            continue
        violations.extend(scan_source(text(path), rel, tree=parsed(path)))
    assert not violations, 'retired region scalar(s) still referenced:\n' + '\n'.join(violations)


def test_the_allowlist_pins_the_exact_number_of_occurrences() -> None:
    for rel, expected in LITERAL_ALLOWLIST.items():
        path = REPO_ROOT / rel
        assert path.is_file(), f'{rel} missing or moved'
        assert wire_name_counts(path.read_text(encoding='utf-8')) == expected, rel


def test_the_uncounted_allowlist_still_needs_its_entries() -> None:
    for rel, names in UNCOUNTED_ALLOWLIST.items():
        counts = wire_name_counts((REPO_ROOT / rel).read_text(encoding='utf-8'))
        assert set(counts) == set(names), f'{rel}: drop an entry that is no longer used'


# ---------------------------------------------------------------------------
# the scanner itself: it must fire on every spelling shape, and only on those
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'snippet',
    [
        "x = src.get('region_bbox_norm')\n",
        'x = {"region_cluster_id": 1}\n',
        # a wire name built from constant parts, or embedded in a longer string
        "y = src.get('region_' + 'bbox_norm')\n",
        'y = src.get(f\'region_{"bbox_norm"}\')\n',
        "y = src.get(''.join(['region_', 'score']))\n",
        "y = src.get('region_%s' % 'bbox_norm')\n",
        "y = src.get('region_{}'.format('score'))\n",
        'script = "ctx._source.region_score = 1"\n',
    ],
)
def test_the_scanner_catches_every_access_shape(snippet: str) -> None:
    assert scan_source(snippet), snippet


@pytest.mark.parametrize(
    'snippet',
    [
        'x = box.bbox_norm\n',
        'x = b.score\n',
        "x = doc['bbox_norm']\n",
        'f = open(p)\ny = f.text\n',
        "x = 'region_status'\n",
        'def f():\n    """Mentions region_bbox_norm in prose."""\n',
        "x = 'region_text_disabled'\ny = 'region_detector_chain'\n",
        "y = src.get('region_' + name)\n",
        # a dotted import path of a repo module is a module name, not a storage name
        "TASK_MODULES = ('src.tasks.region_text',)\n",
        "m = importlib.import_module('scripts.curation.region_score')\n",
    ],
)
def test_the_scanner_ignores_per_box_element_access_and_live_names(snippet: str) -> None:
    assert scan_source(snippet) == [], snippet


@pytest.mark.parametrize(
    'snippet',
    [
        "x = src.get('region_text')\n",
        "x = 'doc.region_score'\n",
        "x = 'srcx.region_text'\n",
        "x = 'src.tasks.region_text = 1'\n",
    ],
)
def test_a_module_path_exemption_does_not_hide_a_real_use(snippet: str) -> None:
    assert scan_source(snippet), snippet


def test_the_allowlist_exempts_exactly_its_literals() -> None:
    overlay = 'src/services/labeling/region_overlay.py'
    assert scan_source("K = 'region_text'\n", overlay) == []
    assert scan_source("K = 'region_bbox_norm'\n", overlay) != []
    assert scan_source("K = 'region_text'\n", 'src/other.py') != []


def test_the_allowlist_exempts_only_its_pinned_count() -> None:
    sorts = 'src/services/curation/review_sorts.py'
    one = "a = 'region_score'\n"
    assert scan_source(one, sorts) == []
    assert len(scan_source(one + "b = 'region_score'\n", sorts)) == 1
    # an embedded spelling counts the same as a whole literal
    assert len(scan_source(one + "b = 'ctx._source.region_score = 1'\n", sorts)) == 1
    # and a name the file is not allowed is flagged however often it is spelled
    assert scan_source("a = 'region_bbox_norm'\n", sorts) != []


def test_a_path_to_a_repo_file_in_a_string_is_not_a_retired_name() -> None:
    assert scan_source("COMMENT = 'the twin of src/domain/region_text.lookalike_key'") == []
    assert scan_source("PATH = 'src/domain/region_text.py'") == []


def test_a_retired_name_in_an_ordinary_string_or_beside_a_made_up_path_is_still_found() -> None:
    assert scan_source("TEXT = 'reads region_text of the item'", 'a.py') == [
        "a.py:1: 'region_text'"
    ]
    assert scan_source("TEXT = 'src/nowhere/region_text.lookalike_key'", 'a.py') == [
        "a.py:1: 'region_text'"
    ]
