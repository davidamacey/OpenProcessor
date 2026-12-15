"""The privacy display decision core: what a face or a plate looks like on each surface (plan 15 section 4.2).

One action per subject (``face``, ``plate``) per surface (``in_app``, ``shares``, ``exports``), each ``show``,
``blur`` or ``hide`` (an opaque cover), every one ``show`` until a person changes it. The order is
``show`` < ``blur`` < ``hide``. :func:`effective_action` is the one function every reader calls; :func:`text_served`
is the text gate. Both fail closed: a row that does not parse, or a value outside the lists, raises
:class:`PrivacyRowError`, and no reader guesses ``show``.

A file that leaves through a share takes the stricter of the ``shares`` and ``exports`` actions
(:func:`share_file_action`). Workspace dataset exports are training data and never go through this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, get_args


if TYPE_CHECKING:
    from collections.abc import Mapping

Action = Literal['show', 'blur', 'hide']
Subject = Literal['face', 'plate']
Surface = Literal['in_app', 'shares', 'exports']

ACTION_ORDER: Final = get_args(Action)

ACTION_COLUMNS: Final[Mapping[tuple[Subject, Surface], str]] = {
    ('face', 'in_app'): 'face_in_app',
    ('face', 'shares'): 'face_shares',
    ('face', 'exports'): 'face_exports',
    ('plate', 'in_app'): 'plate_in_app',
    ('plate', 'shares'): 'plate_shares',
    ('plate', 'exports'): 'plate_exports',
}
"""The column of ``privacy_policies`` that holds the action of a subject on a surface."""


class PrivacyRowError(ValueError):
    """A privacy row or a value that does not parse: the caller must not guess ``show``."""


def parse_action(value: object) -> Action | None:
    """The action ``value`` names, or ``None`` when it is none of :data:`ACTION_ORDER`."""
    return next((action for action in ACTION_ORDER if action == value), None)


def _checked(value: object, what: str) -> Action:
    action = parse_action(value)
    if action is not None:
        return action
    raise PrivacyRowError(f'{what}: {value!r} is not one of {", ".join(ACTION_ORDER)}')


@dataclass(frozen=True)
class PrivacyValues:
    """The six actions of a project; the default is what a project with no row reads as: all ``show``."""

    face_in_app: Action = 'show'
    face_shares: Action = 'show'
    face_exports: Action = 'show'
    plate_in_app: Action = 'show'
    plate_shares: Action = 'show'
    plate_exports: Action = 'show'

    def __post_init__(self) -> None:
        for column in ACTION_COLUMNS.values():
            _checked(getattr(self, column), column)


def parse_values(row: Mapping[str, object]) -> PrivacyValues:
    """The actions of one ``privacy_policies`` row (a mapping by column name).

    Raises:
        PrivacyRowError: a column is missing, null or not an action.
    """
    values: dict[str, Action] = {}
    for column in ACTION_COLUMNS.values():
        if column not in row:
            raise PrivacyRowError(f'{column}: missing from the privacy row')
        values[column] = _checked(row[column], column)
    return PrivacyValues(**values)


def effective_action(values: PrivacyValues, subject: Subject, surface: Surface) -> Action:
    """The action for ``subject`` on ``surface``.

    Raises:
        PrivacyRowError: ``subject`` or ``surface`` is not one of the lists.
    """
    try:
        column = ACTION_COLUMNS[subject, surface]
    except KeyError:
        raise PrivacyRowError(f'no action for subject {subject!r} on surface {surface!r}') from None
    return _checked(getattr(values, column), column)


def stricter(first: Action, second: Action) -> Action:
    """The stronger of two actions (``hide`` over ``blur`` over ``show``)."""
    return max(_checked(first, 'first'), _checked(second, 'second'), key=ACTION_ORDER.index)


def share_file_action(values: PrivacyValues, subject: Subject) -> Action:
    """The action for a file that leaves through a share (a download or a zip): the stricter of ``shares`` and
    ``exports``."""
    return stricter(
        effective_action(values, subject, 'shares'), effective_action(values, subject, 'exports')
    )


def text_served(action: Action, switch: bool | None) -> bool:
    """Whether plate or face text may be served: only under ``show`` and, on a share or an export, only when that
    share's or request's ``include_plate_text`` is true. ``switch`` is ``None`` in the person's own app, which has
    no such switch.

    Raises:
        PrivacyRowError: ``action`` is not an action, or ``switch`` is neither ``None`` nor a bool.
    """
    if switch is not None and not isinstance(switch, bool):
        raise PrivacyRowError(f'text switch: {switch!r} is not a bool or None')
    return _checked(action, 'action') == 'show' and switch is not False
