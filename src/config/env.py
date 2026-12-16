"""Typed environment reads: the one place ``src`` touches ``os.environ``.

An unset or blank variable yields the caller's default. A value that is set
but malformed or out of range raises :class:`EnvError` naming the variable, so
a typo in ``.env`` refuses startup instead of silently running on a default.
"""

from __future__ import annotations

import math
import os
from pathlib import Path


TRUE_VALUES = frozenset({'1', 'true', 'yes', 'on'})
FALSE_VALUES = frozenset({'0', 'false', 'no', 'off'})


class EnvError(ValueError):
    """A set environment variable holds a value the reader cannot use."""

    def __init__(self, name: str, value: str, why: str):
        super().__init__(f'environment variable {name}={value!r}: {why}')
        self.name = name
        self.why = why
        """What is wrong, without the value."""


def env_raw(name: str) -> str | None:
    """The value exactly as set (``None`` only when unset), for readers where a
    blank value is itself an override, such as an emptied profile field."""
    return os.environ.get(name)


def env_optional_str(name: str) -> str | None:
    """The stripped value, or ``None`` when unset or blank."""
    value = os.environ.get(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def env_str(name: str, default: str = '') -> str:
    """The stripped value, or ``default`` when unset or blank."""
    value = env_optional_str(name)
    return default if value is None else value


def env_choice[T: str](name: str, choices: tuple[T, ...], default: T) -> T:
    """The value, which must be one of ``choices``, or ``default`` when unset or blank."""
    raw = env_optional_str(name)
    if raw is None:
        return default
    for choice in choices:
        if raw.lower() == choice:
            return choice
    raise EnvError(name, raw, f'must be one of {", ".join(choices)}')


def env_path(name: str, default: Path | str) -> Path:
    return Path(env_str(name, str(default)))


def env_optional_path(name: str) -> Path | None:
    value = env_optional_str(name)
    return None if value is None else Path(value)


def env_int(
    name: str, default: int, *, minimum: int | None = None, maximum: int | None = None
) -> int:
    raw = env_optional_str(name)
    if raw is None:
        return default
    return parse_int(name, raw, minimum=minimum, maximum=maximum)


def parse_int(
    name: str, raw: str, *, minimum: int | None = None, maximum: int | None = None
) -> int:
    """``raw`` (already stripped) read as :func:`env_int` reads a set variable, for a value that is not in the
    environment (the upgrade's import of a moved setting)."""
    try:
        value = int(raw)
    except ValueError:
        raise EnvError(name, raw, 'not an integer') from None
    _check_range(name, raw, value, minimum, maximum)
    return value


def env_float(
    name: str,
    default: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    raw = env_optional_str(name)
    if raw is None:
        return default
    return parse_float(name, raw, minimum=minimum, maximum=maximum)


def parse_float(
    name: str, raw: str, *, minimum: float | None = None, maximum: float | None = None
) -> float:
    """``raw`` (already stripped) read as :func:`env_float` reads a set variable, for a value that is not in the
    environment (the upgrade's import of a moved setting)."""
    try:
        value = float(raw)
    except ValueError:
        raise EnvError(name, raw, 'not a number') from None
    if not math.isfinite(value):
        raise EnvError(name, raw, 'not a finite number')
    _check_range(name, raw, value, minimum, maximum)
    return value


def env_bool(name: str, default: bool = False) -> bool:
    raw = env_optional_str(name)
    if raw is None:
        return default
    return parse_bool(name, raw)


def parse_bool(name: str, raw: str) -> bool:
    """``raw`` (already stripped) read as :func:`env_bool` reads a set variable."""
    lowered = raw.lower()
    if lowered in TRUE_VALUES:
        return True
    if lowered in FALSE_VALUES:
        return False
    raise EnvError(name, raw, f'not a boolean (use one of {sorted(TRUE_VALUES | FALSE_VALUES)})')


def env_is_set(name: str) -> bool:
    """Whether the variable exists at all, even blank."""
    return name in os.environ


def env_names_with_prefix(prefix: str) -> list[str]:
    return sorted(k for k in os.environ if k.startswith(prefix))


def child_env(**overrides: str) -> dict[str, str]:
    """This process's environment with ``overrides`` set, for a subprocess it starts."""
    return {**os.environ, **overrides}


def _check_range(
    name: str, raw: str, value: float, minimum: float | None, maximum: float | None
) -> None:
    if minimum is not None and value < minimum:
        raise EnvError(name, raw, f'below the minimum {minimum}')
    if maximum is not None and value > maximum:
        raise EnvError(name, raw, f'above the maximum {maximum}')
