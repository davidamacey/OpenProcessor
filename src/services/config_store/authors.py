"""Who a config document or the settings name as their author, outward.

The database holds the person as an integer key (``*_user_key``, filled from ``op_scope_user()``) beside a plain
label (``system``, ``user`` or a script's name). The wire names a person by public id, and another person's
``users`` row is not readable to a person's own actor, so the keys of a batch of documents resolve in one read
through the people directory (``src.services.sharing.directory``), never one per row. A person who left, or a
write nobody made, shows its label.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.services.sharing import directory


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


async def public_ids(keys: Iterable[int | None]) -> dict[int, str]:
    """The public id of each person among ``keys`` (one read, none when no key is a person)."""
    wanted = {k for k in keys if k is not None}
    if not wanted:
        return {}
    return {key: str(pick.user_id) for key, pick in (await directory.picks_of(wanted)).items()}


def author(label: str, key: int | None, ids: Mapping[int, str]) -> str:
    """The person's public id when known, else the writer's label."""
    return label if key is None else ids.get(key, label)
