"""The filter fields an item's own state answers (15b P1): class, validation, geometry, origin,
review status, the detector's own fields, import ids and the machine flags.

Every clause reads the alias ``s`` (``item_state``). A field that needs another table asks it by
``EXISTS`` on the item's key, so a page statement keeps its index order on ``s``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.queries.item_filter.scope import name_spellings
from src.domain.ingest_class_sources import (
    classifier_class_sources,
    unlabeled_proposal_class_sources,
)
from src.domain.wire_ids import parse_dashed


if TYPE_CHECKING:
    from src.db.queries.item_filter.scope import Binder, FilterScope
    from src.domain.item_filter import ItemFilter

FIELDS = frozenset(
    {
        'class_names',
        'exclude_class_names',
        'conf_min',
        'conf_max',
        'min_area',
        'max_area',
        'max_rank',
        'origin',
        'review_status',
        'class_id',
        'import_id',
        'label_source',
        'class_source',
        'label_validated',
        'proposed_by_import',
        'has_pose',
        'needs_new_class',
        'review_dismissed',
        'audit_outcome',
        'min_blur_ratio',
        'min_box_sharpness',
        'max_box_exposure',
        'classifier_conf_lt',
        'detector_class_names',
        'detector_conf_min',
        'detector_conf_max',
    }
)

HUMAN_CLASS_SOURCES: tuple[str, ...] = ('human', 'human_move')
_ON_DETECTION = 'SELECT 1 FROM detections d WHERE d.item_key = s.item_key'
_ON_PROPOSAL_DETECTION = (
    'SELECT 1 FROM detections d JOIN analysers a ON a.analyser_id = d.analyser_id '
    "WHERE d.item_key = s.item_key AND d.import_id IS NOT NULL AND a.kind <> 'import'"
)
_ON_POSE_DETECTION = f'{_ON_DETECTION} AND d.keypoints IS NOT NULL'
_ON_OPEN_VOCAB_DETECTION = (
    'SELECT 1 FROM detections d JOIN analysers a ON a.analyser_id = d.analyser_id '
    "WHERE d.item_key = s.item_key AND a.kind = 'open_vocab'"
)

# Written as a literal, never a parameter: the partial index of the review queue (X4) is used only
# when the planner can prove its predicate from the statement text.
PENDING_REVIEW = 'NOT s.class_validated AND NOT s.excluded AND s.review_dismissed_at IS NULL'


def _flag(column: str, wanted: bool) -> str:
    return f's.{column}' if wanted else f'NOT s.{column}'


def _is_set(column: str, wanted: bool) -> str:
    return f's.{column} IS NOT NULL' if wanted else f's.{column} IS NULL'


def _class_names_clause(scope: FilterScope, b: Binder) -> str:
    """A registry class by its family; a name the registry lacks, by the detector's proposal on
    items that have no class."""
    branches: list[str] = []
    if scope.class_family:
        branches.append(f's.class_id = ANY({b.bind(list(scope.class_family), cast="integer[]")})')
    if scope.proposal_names:
        proposals = b.bind(name_spellings(list(scope.proposal_names)), cast='text[]')
        branches.append(
            f's.class_id IS NULL AND EXISTS ({_ON_DETECTION} AND lower(d.proposal_name) = ANY({proposals}))'
        )
    return '(' + ' OR '.join(f'({x})' for x in branches) + ')' if branches else 'FALSE'


def _class_clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    out: list[str] = []
    if f.class_names:
        out.append(_class_names_clause(scope, b))
    if f.exclude_class_names:
        family = b.bind(list(scope.exclude_family), cast='integer[]')
        out.append(f'NOT (coalesce(s.class_id, -1) = ANY({family}))')
    if f.class_id is not None:
        out.append(f's.class_id = ANY({b.bind(list(scope.class_id_family), cast="integer[]")})')
    for column, value in (('label_source', f.label_source), ('class_source', f.class_source)):
        if value:
            out.append(f's.{column} = {b.bind(value)}')
    if f.label_validated is not None:
        out.append(_flag('class_validated', f.label_validated))
    return out


def _geometry_clauses(f: ItemFilter, b: Binder) -> list[str]:
    out: list[str] = []
    if f.conf_min is not None and f.conf_max is not None and f.conf_min > f.conf_max:
        msg = f'conf_min ({f.conf_min}) is greater than conf_max ({f.conf_max})'
        raise ValueError(msg)
    if f.min_area is not None and f.max_area is not None and f.min_area > f.max_area:
        msg = f'min_area ({f.min_area}) is greater than max_area ({f.max_area})'
        raise ValueError(msg)
    for column, op, value in (
        ('class_confidence', '>=', f.conf_min),
        ('class_confidence', '<=', f.conf_max),
        ('area', '>=', f.min_area),
        ('area', '<=', f.max_area),
        ('rank', '<=', f.max_rank),
    ):
        if value is not None:
            out.append(f's.{column} {op} {b.bind(value)}')
    return out


def _detector_clauses(f: ItemFilter, b: Binder) -> list[str]:
    out: list[str] = []
    if f.detector_class_names:
        spellings = b.bind(name_spellings(f.detector_class_names), cast='text[]')
        out.append(f'lower(s.detector_class_name) = ANY({spellings})')
    low, high = f.detector_conf_min, f.detector_conf_max
    if low is not None and high is not None and low >= high:
        msg = f'detector_conf_min ({low}) must be below detector_conf_max ({high})'
        raise ValueError(msg)
    if low is not None:
        out.append(f's.detector_confidence >= {b.bind(low)}')
    if high is not None:
        out.append(f's.detector_confidence < {b.bind(high)}')
    if f.min_blur_ratio is not None:
        # An item with no blur score is not hidden by the clarity slider.
        out.append(
            f'NOT EXISTS ({_ON_DETECTION} AND d.blur_lap_ratio < {b.bind(f.min_blur_ratio)})'
        )
    if f.min_box_sharpness is not None:
        out.append(
            f'NOT EXISTS ({_ON_DETECTION} AND d.blur_lap_var < {b.bind(f.min_box_sharpness)})'
        )
    if f.max_box_exposure is not None:
        out.append(
            f'NOT EXISTS ({_ON_DETECTION} AND '
            f'greatest(d.exposure_dark, d.exposure_bright) > {b.bind(f.max_box_exposure)})'
        )
    if f.proposed_by_import is not None:
        # The machine items a ``propose`` import added: a detector's box that names the import.
        # An imported label's own box belongs to the ``import`` analyser and is not a proposal.
        exists = f'EXISTS ({_ON_PROPOSAL_DETECTION})'
        out.append(exists if f.proposed_by_import else f'NOT {exists}')
    if f.has_pose is not None:
        # one of the item's detections carries key points: the pose model's, whether it made the item or joined it
        posed = f'EXISTS ({_ON_POSE_DETECTION})'
        out.append(posed if f.has_pose else f'NOT {posed}')
    return out


def _origin_clause(origin: str, b: Binder) -> str:
    if origin == 'import':
        return 's.import_ids IS NOT NULL'
    if origin == 'human':
        return f's.class_source = ANY({b.bind(list(HUMAN_CLASS_SOURCES), cast="text[]")})'
    if origin == 'drawn':
        # A person drew the box: human geometry on an item no detector ever named.
        return "(s.geometry_source = 'human' AND s.detector_class_name IS NULL)"
    if origin == 'sam3':
        return f'EXISTS ({_ON_OPEN_VOCAB_DETECTION})'
    others = ' OR '.join(_origin_clause(o, b) for o in ('import', 'human', 'sam3'))
    return f'NOT ({others})'


def _review_clause(status: str) -> str:
    if status == 'validated':
        return 's.class_validated'
    if status == 'dismissed':
        return 's.review_dismissed_at IS NOT NULL'
    if status == 'excluded':
        return 's.excluded'
    return f'({PENDING_REVIEW})'


def _state_clauses(f: ItemFilter, b: Binder) -> list[str]:
    out: list[str] = []
    if f.origin:
        out.append('(' + ' OR '.join(_origin_clause(o, b) for o in f.origin) + ')')
    if f.review_status:
        out.append('(' + ' OR '.join(_review_clause(s) for s in f.review_status) + ')')
    if f.import_id:
        wanted = parse_dashed(f.import_id)
        if wanted is None:
            msg = f'import_id {f.import_id!r} is not an import id'
            raise ValueError(msg)
        out.append(f's.import_ids @> ARRAY[{b.bind(wanted, cast="uuid")}]')
    if f.needs_new_class is not None:
        out.append(_flag('needs_new_class', f.needs_new_class))
    if f.review_dismissed is not None:
        out.append(_is_set('review_dismissed_at', f.review_dismissed))
    if f.audit_outcome:
        outcomes = b.bind(list(f.audit_outcome), cast='text[]')
        out.append(f's.audit_sample AND s.class_validated AND s.audit_outcome = ANY({outcomes})')
    if f.classifier_conf_lt is not None:
        # Items a classifier scored below the bound, or that carry only an unlabeled proposal:
        # a plain range would silently drop the latter.
        classifier = b.bind(sorted(classifier_class_sources()), cast='text[]')
        proposals = b.bind(sorted(unlabeled_proposal_class_sources()), cast='text[]')
        out.append(
            f'((s.class_source = ANY({classifier}) AND s.class_confidence < '
            f'{b.bind(f.classifier_conf_lt)}) OR s.class_source = ANY({proposals}))'
        )
    return out


def clauses(f: ItemFilter, scope: FilterScope, b: Binder) -> list[str]:
    """The conjuncts of the fields this module answers, in a fixed order."""
    return [
        *_class_clauses(f, scope, b),
        *_geometry_clauses(f, b),
        *_detector_clauses(f, b),
        *_state_clauses(f, b),
    ]


def visibility_clauses(*, include_test: bool, include_excluded: bool) -> list[str]:
    """The browse defaults: hold-out and set-aside items stay hidden unless asked for. Separate
    from the filter because only a browse hides them."""
    out: list[str] = []
    if not include_test:
        out.append('NOT s.holdout')
    if not include_excluded:
        out.append('NOT s.excluded')
    return out
