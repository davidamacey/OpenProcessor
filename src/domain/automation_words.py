"""The served words of rules with actions: the trigger and action labels and option lists, the preview and run
sentences and the refusals (UX rule 3.9: the screen renders these, it decides none)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.domain.automations import ACTION_KINDS, NEEDS, TRIGGER_KINDS


if TYPE_CHECKING:
    from collections.abc import Mapping

TRIGGER_LABELS: Final[Mapping[str, str]] = {
    'ingested': 'When a photo is added',
    'text_read': 'When text is read',
    'meanings_done': 'When the things in a photo are found',
    'person_confirmed': 'When a person is confirmed in a photo',
}
ACTION_LABELS: Final[Mapping[str, str]] = {
    'add_to_album': 'Add to an album',
    'add_keyword': 'Add a keyword',
    'set_favourite': 'Make a favourite',
    'archive': 'Archive',
}

MEANING_IN_FILTER: Final = (
    'A rule filter cannot hold a search by meaning; use the other tests of the rule builder.'
)
TOO_MANY_RULES: Final = 'A library holds at most {n} rules; delete one first.'
NO_RULE: Final = 'There is no such rule in this library.'
RULE_CHANGED: Final = 'The rule was saved by another request meanwhile; reload it and save again.'
RULE_ID_TAKEN: Final = 'That rule id belongs to something else.'
NO_ALBUM: Final = 'An action names an album this library does not have.'
RULE_OFF: Final = 'This rule is off; turn it on before you run it.'
RUN_BUSY: Final = (
    "This library's rules are running now; run this one again when they have finished."
)
RUN_KIND_LABEL: Final = 'Run of a rule'
FAVOURITES_ALBUM: Final = (
    'The Favourites album is kept by the favourite mark; use the Make a favourite action.'
)


def _photos(n: int) -> str:
    return f'{n:,} photo' if n == 1 else f'{n:,} photos'


def trigger_options() -> list[tuple[str, str]]:
    """``(kind, label)`` of each trigger, in the order the editor lists them."""
    return [(kind, TRIGGER_LABELS[kind]) for kind in TRIGGER_KINDS]


def action_options() -> list[tuple[str, str, str | None]]:
    """``(kind, label, needs)`` of each action, in the order the editor lists them."""
    return [(kind, ACTION_LABELS[kind], NEEDS[kind]) for kind in ACTION_KINDS]


def preview_sentence(n: int, *, capped: bool, unknown: bool) -> str:
    if unknown:
        return 'The count took too long; the rule is still checked photo by photo when it runs.'
    if n == 0:
        return 'The rule would act on no photo now.'
    prefix = 'at least ' if capped else ''
    return f'The rule would act on {prefix}{_photos(n)} now.'


def run_sentence(params: Mapping[str, object]) -> str:
    """What one run of one action did, from the operation's params."""
    n = params.get('n_photos', 0)
    photos = _photos(n if isinstance(n, int) and not isinstance(n, bool) else 0)
    match params.get('action'):
        case 'add_to_album':
            return f'Added {photos} to {params.get("target") or "an album"}'
        case 'add_keyword':
            return f'Gave {photos} the keyword {params.get("target") or ""}'.rstrip()
        case 'set_favourite':
            return f'Made {photos} favourites'
        case 'archive':
            return f'Archived {photos}'
    return f'Changed {photos}'


def operation_sentence(params: Mapping[str, object]) -> str:
    """The line of the operations list: the rule's name and what it did."""
    title = params.get('rule_title')
    done = run_sentence(params)
    return f'Rule {title}: {done}' if isinstance(title, str) and title else f'Rule: {done}'


def undo_sentence(params: Mapping[str, object]) -> str:
    """The words of the undo of a run, true whether the run had ended or was still going (the undo stops it
    before it withdraws what it wrote)."""
    title = params.get('rule_title')
    rule = f'rule {title}' if isinstance(title, str) and title else 'the rule'
    return (
        f'Undid this run of {rule}; it writes nothing more. The rule does not act on these photos again '
        'and stays on for photos that reach it later; turn it off to stop it.'
    )


def run_now_label(title: str) -> str:
    """The label of a run a person started for one rule."""
    return f'Run of the rule {title}' if title else RUN_KIND_LABEL
