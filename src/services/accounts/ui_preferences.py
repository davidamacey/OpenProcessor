"""The signed-in person's interface preferences: what the screens remember about them across devices.

Thin over :mod:`src.domain.ui_preferences` (the allow-list and the merge) and
:mod:`src.db.repos.ui_preferences` (the person's own row). A change locks the row while it reads and
writes, so a tile size set on a phone and a sidebar group folded on a laptop at the same moment both land.
"""

from __future__ import annotations

from src.db.repos import ui_preferences as repo
from src.domain import ui_preferences as rules
from src.schemas.curation.accounts import UiPreferences, UiPreferencesPatch
from src.services.accounts.credentials import person_tx


async def read(user_key: int) -> UiPreferences:
    """``GET /account/ui_preferences``: every preference with the person's choice or its default."""
    async with person_tx(user_key, 'ui preferences') as session:
        return UiPreferences.model_validate(rules.read(await repo.read(session, user_key)))


async def change(user_key: int, body: UiPreferencesPatch) -> UiPreferences:
    """``PATCH /account/ui_preferences``: the keys named change, every other keeps its value."""
    changes = body.model_dump(exclude_unset=True, exclude_none=True)
    async with person_tx(user_key, 'ui preferences') as session:
        stored = await repo.read(session, user_key, for_update=True)
        document = rules.merged(stored, changes)
        await repo.write(session, user_key, document)
        return UiPreferences.model_validate(document)
