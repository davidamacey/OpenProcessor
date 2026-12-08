"""Rules with a closed list of actions: the triggers, the actions and the pure checks of a rule's document.

A rule is a revisioned document of kind ``library_automation``: a trigger (a state a photo has reached), a
filter in the rule grammar and actions from the closed list below. There is no webhook and no code: a kind
that is not in :data:`ACTION_KINDS` is refused, so the list can only grow in this file, with its writer.

Pure: the service reads and writes, this module only says what is allowed.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.wire_ids import parse_dashed


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

TRIGGER_KINDS: Final = ('ingested', 'text_read', 'meanings_done', 'person_confirmed')
ACTION_KINDS: Final = ('add_to_album', 'add_keyword', 'set_favourite', 'archive')

LEDGER_KIND_OF_TRIGGER: Final[Mapping[str, str]] = {
    'text_read': 'text_reader',
    'meanings_done': 'meanings',
}
"""The ``analysis_ledger`` kind whose ``done`` row is the state a trigger waits for. ``ingested`` waits for the
photo's own row and ``person_confirmed`` for a ``face_confirmed`` claim."""

NEEDS: Final[Mapping[str, str | None]] = {
    'add_to_album': 'album',
    'add_keyword': 'keyword',
    'set_favourite': None,
    'archive': None,
}
"""What each action asks of the person besides its kind."""

MAX_RULES: Final = 200
"""Rules of one library: the tick and the list read them all."""
WINDOW_KEYS: Final = 10_000
"""Keys one rule reads in one run (a run is bounded, the next tick goes on from the cursor)."""


class AutomationError(ValueError):
    """A rule that cannot be saved; the message is served as it is (422)."""


@dataclass(frozen=True)
class Action:
    """One action of a stored rule, with the id it keeps across revisions."""

    action_id: str
    kind: str
    album_id: str | None
    keyword: str | None


def parse_actions(actions: Sequence[Mapping[str, object]]) -> list[Action]:
    """The actions of a stored document, each with its id; a document that lacks one or holds a kind outside the
    closed list does not load (the run then does nothing for that rule: it fails closed).

    Raises:
        AutomationError: an action without an id, with an unknown kind, or without what its kind needs.
    """
    out = []
    for raw in actions:
        kind = raw.get('kind')
        action_id = raw.get('action_id')
        album, keyword = raw.get('album_id'), raw.get('keyword')
        if kind not in ACTION_KINDS or not isinstance(action_id, str) or not action_id:
            msg = 'a rule holds an action that is not on the list or has no id'
            raise AutomationError(msg)
        need = NEEDS[kind]
        if (need == 'album') != isinstance(album, str) or (need == 'keyword') != isinstance(
            keyword, str
        ):
            msg = f'the action {kind} does not hold what it needs'
            raise AutomationError(msg)
        out.append(
            Action(
                action_id,
                kind,
                album if isinstance(album, str) else None,
                keyword if isinstance(keyword, str) else None,
            )
        )
    return out


def album_uuid(album_id: str) -> str:
    """The canonical form of an album's wire id.

    Raises:
        AutomationError: not a UUID.
    """
    if parse_dashed(album_id) is None:
        msg = f'{album_id!r} is not an album id'
        raise AutomationError(msg)
    return album_id


def assign_action_ids(
    actions: Sequence[Mapping[str, object]],
    previous: Mapping[str, Action],
    mint: Callable[[], str] = lambda: str(uuid.uuid4()),
) -> list[dict[str, object]]:
    """The actions of a save with an id each. A new action (no id) gets a fresh one. An action that names an id
    keeps it when the previous revision held that id and the action is the same thing (its kind and its album or
    keyword unchanged); when the person changed what it does, it is a new action with a new id, so the photos the
    old one acted on are not skipped for the new target. Two ``add_to_album`` actions are two ids.

    Raises:
        AutomationError: an id the previous revision did not hold, or one named twice.
    """
    seen: set[str] = set()
    out: list[dict[str, object]] = []
    for raw in actions:
        action_id = raw.get('action_id')
        if action_id is not None:
            before = previous.get(str(action_id))
            if before is None:
                msg = 'an action names an id this rule does not have; leave the id out for a new action'
                raise AutomationError(msg)
            if (before.kind, before.album_id, before.keyword) != (
                raw.get('kind'),
                raw.get('album_id'),
                raw.get('keyword'),
            ):
                action_id = None
        if action_id is None:
            action_id = mint()
        if action_id in seen:
            msg = 'two actions of a rule share one id'
            raise AutomationError(msg)
        seen.add(str(action_id))
        out.append({**raw, 'action_id': action_id})
    return out
