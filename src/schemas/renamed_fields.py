"""Request fields whose name changed with the model server's: an old one is refused, naming the new one.

No alias: the old value is never read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


RENAMED_FIELDS: Final[dict[str, str]] = {
    'triton_name': 'served_name',
    'triton_model': 'served_model',
}


def renamed_field_message(names: Iterable[str]) -> str | None:
    """What to say about the first old field among ``names``, or None."""
    given = set(names)
    for old, new in RENAMED_FIELDS.items():
        if old in given:
            return f'`{old}` was renamed: send `{new}` instead'
    return None


def refuse_renamed_fields(data: Any) -> Any:
    """The body of a ``model_validator(mode='before')``."""
    if isinstance(data, dict) and (message := renamed_field_message(data)):
        raise ValueError(message)
    return data


#: Backend values renamed with the fields. A custom model's backend is free text (plugins register
#: their own), so the old value would be accepted and fail late in the job.
RENAMED_BACKENDS: Final = {'triton': 'frame_engine'}


def refuse_renamed_backends(backend: str, options: Mapping[str, Any]) -> None:
    """Raise, naming the new value, for a model that still asks for a renamed backend."""
    for value in (backend, options.get('secondary_backend')):
        if isinstance(value, str) and value in RENAMED_BACKENDS:
            msg = f'backend `{value}` was renamed: send `{RENAMED_BACKENDS[value]}` instead'
            raise ValueError(msg)
