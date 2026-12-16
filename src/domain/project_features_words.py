"""The words of a project's Features screen: a label and a line of help for every setting, and the labels of the
scores choice. Served by ``GET {project}/settings/features`` so no screen holds its own."""

from __future__ import annotations

from typing import Final


FIELD_WORDS: Final[dict[str, tuple[str, str]]] = {
    'scores': (
        'Item scores',
        (
            'Quality scores for each item (how likely its label is wrong, how unusual it is) that you can sort '
            'by. Shadow computes them without offering them as a sort.'
        ),
    ),
    'semantic_search': (
        'Search by meaning',
        'Find items by describing them in words. Turn it off to hide the search box.',
    ),
    'viz_projection': (
        'Map of the vectors',
        'A two-dimensional map of this project that you can draw a selection on.',
    ),
    'select_diverse': (
        'Diverse selection',
        'Pick items that are different from each other, so a small set covers the whole cluster.',
    ),
    'generic_terms': (
        'Too-general class names',
        (
            'A proposed class name that matches one of these whole names is flagged instead of offered as a new '
            'class (for example thing or object).'
        ),
    ),
    'non_object_terms': (
        'Names that are not an object',
        (
            'A proposed class name that is, or contains, one of these words is flagged (for example blur or '
            'empty scene). A word ending in * matches names that start with it; one starting with * matches '
            'names that end with it.'
        ),
    ),
    'probe_actionable_min_confidence': (
        'Confidence to offer the model class',
        (
            'The least confidence the probe model needs before "accept the model class" is offered for an item '
            'it disagrees with.'
        ),
    ),
}

SCORES_LABELS: Final[dict[str, str]] = {
    'off': 'Off',
    'shadow': 'Compute only (shadow)',
    'on': 'On',
}
