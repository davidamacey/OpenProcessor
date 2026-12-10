"""The ``suppression`` object of a detector on the frame-engine plan wire (the Rust parser mirrors it; the plan
cases pin both): any of ``conf`` and ``iou`` (0 to 1), ``agnostic`` (a boolean) and ``max_det`` (1 to
:data:`~src.domain.suppression.MAX_DET`); a missing field is the model's own value."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, Literal

from src.domain.suppression import MAX_DET, SuppressionSettings


if TYPE_CHECKING:
    from collections.abc import Callable

FIELDS: Final = frozenset({'conf', 'iou', 'agnostic', 'max_det'})
Fault = Literal['bad_field', 'unknown_field']


def parse_suppression(
    raw: Any, where: str, fail: Callable[[Fault, str], Exception]
) -> SuppressionSettings:
    """``raw`` (the value of ``suppression`` at ``where``) as settings.

    Raises:
        Exception: ``fail('unknown_field' | 'bad_field', '<where>.suppression[.<field>]')`` for what is
            not an object of the four fields, or a field out of bounds.
    """
    name = f'{where}.suppression'
    if not isinstance(raw, dict):
        raise fail('bad_field', name)
    unknown = sorted(set(raw) - FIELDS)
    if unknown:
        raise fail('unknown_field', f'{name}.{unknown[0]}')

    def number(key: str) -> float | None:
        if key not in raw:
            return None
        value = raw[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0.0 <= value <= 1.0
        ):
            raise fail('bad_field', f'{name}.{key}')
        return float(value)

    agnostic = raw.get('agnostic')
    if 'agnostic' in raw and not isinstance(agnostic, bool):
        raise fail('bad_field', f'{name}.agnostic')
    max_det = raw.get('max_det')
    if 'max_det' in raw and (
        isinstance(max_det, bool) or not isinstance(max_det, int) or not 1 <= max_det <= MAX_DET
    ):
        raise fail('bad_field', f'{name}.max_det')
    return SuppressionSettings(
        conf=number('conf'), iou=number('iou'), agnostic=agnostic, max_det=max_det
    )
