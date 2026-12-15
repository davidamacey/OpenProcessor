"""Which names the import knows and where each one lands.

A moved setting (``RETIRED_MOVED_ENV`` of ``scripts/lib/retired_env.sh``) gets one entry here in the card that moves
it. This card registers none. An entry names the section and the field of the server settings the value lands in;
the value is checked by the field's own model (:mod:`src.schemas.curation.admin_settings`), the one definition of its
type and bounds, so a value the environment reader would have refused is refused here too. A name that needs more
than the string (a list the environment wrote with spaces) gives ``parse``.

Settings of one project (plan 25 cards E8, E9a, E9b) add their own entry type beside :class:`ServerField`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class ServerField:
    """A name whose value lands in one field of one section of the server settings."""

    section: str
    field: str
    parse: Callable[[str], Any] | None = None
    """``None``: the string goes to the field's model as it is (booleans and numbers read from text)."""


type Handler = ServerField


def handlers() -> dict[str, Handler]:
    """Every registered name, built fresh on each call (a card adds its lines to the literal, no module holds a
    mutable table)."""
    return {}
