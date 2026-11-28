"""Ready-made rules a person can save as a smart album.

A preset is a title, a help line and a rule of ``library_rule/1`` written with fields the families
serve; a preset is offered only when every field it names is served (:func:`served`), never faked.
Saving one goes through the smart album's own create route, so its list is exactly the same rule
written by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.domain.library_rules import conditions


if TYPE_CHECKING:
    from collections.abc import Collection


@dataclass(frozen=True)
class PresetRow:
    """One preset: a stable id, its words and its rule."""

    preset_id: str
    title: str
    help: str
    rule: dict[str, Any]


def _all(*rules: dict[str, Any]) -> dict[str, Any]:
    return {'match': 'all', 'rules': list(rules)}


PRESETS: tuple[PresetRow, ...] = (
    PresetRow(
        'no_place',
        'Photos with no place',
        'Photos that have no position yet, so you can place them.',
        _all({'field': 'has_location', 'op': 'is', 'value': False}),
    ),
    PresetRow(
        'no_album',
        'Photos in no album',
        'Photos you have not put in any album yet.',
        _all({'field': 'not_in_album', 'op': 'is', 'value': True}),
    ),
    PresetRow(
        'on_this_day',
        'On this day',
        "Photos taken on today's date in any year.",
        _all({'field': 'on_this_day', 'op': 'is', 'value': True}),
    ),
    PresetRow(
        'screenshots',
        'Screenshots, documents and receipts',
        'Photos the library recognises as a screenshot, a document or a receipt.',
        _all({'field': 'utility', 'op': 'is', 'value': True}),
    ),
    PresetRow(
        'favourites_no_keyword',
        'Favourites without a keyword',
        'Photos you starred that still have no keyword.',
        _all(
            {'field': 'favourite', 'op': 'is', 'value': True},
            {'field': 'has_keyword', 'op': 'is', 'value': False},
        ),
    ),
)


def served(fields: Collection[str]) -> list[PresetRow]:
    """The presets whose every field is among ``fields`` (the served rule field names), in order."""
    return [p for p in PRESETS if all(c['field'] in fields for c in conditions(p.rule))]


__all__ = ['PRESETS', 'PresetRow', 'served']
