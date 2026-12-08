"""Wire models of chapter 15 (sharing), the account side: user groups, the people directory, email
preferences and the remote-access checks.

Spec: chapter 15's ``INTERFACE.md`` sections 10, 11 and 13. The shared vocabulary, ids and bounds come
from ``sharing`` (one copy).
"""

from __future__ import annotations

from typing import get_args

from pydantic import Field

from src.schemas.curation.library_organise import (
    MAX_PAGE,
    LibraryResponse,
    LibraryWire,
    collect_wire_models,
    example,
    sample,
)
from src.schemas.curation.sharing import (
    ADDED_AT,
    GROUP_ID,
    MAX_GROUP_MEMBERS,
    MAX_GROUP_NAME,
    MAX_PICKS,
    USER_ID,
    NotificationKind,
    RemoteCheckId,
    RemoteCheckState,
)


# --- user groups and the people directory ------------------------------------------------


class UserPick(LibraryResponse):
    """One active person the share dialog may pick."""

    model_config = example(user_id=USER_ID, display_name='Sam', address_hint='s***@example.org')

    user_id: str
    display_name: str
    address_hint: str | None = Field(
        description='A masked address (`s***@host`) to tell two people of one name apart; null with none.'
    )


class UserPicks(LibraryResponse):
    """``GET {U}/people?q=``: at most 20 people whose name starts with the query."""

    model_config = example(picks=[sample(UserPick)])

    picks: list[UserPick] = Field(max_length=MAX_PICKS)


class UserGroup(LibraryResponse):
    """One group of accounts a person made ("Family")."""

    model_config = example(
        group_id=GROUP_ID,
        name='Family',
        n_members=2,
        members=[sample(UserPick)],
        created_at=ADDED_AT,
    )

    group_id: str
    name: str
    n_members: int = Field(ge=0)
    members: list[UserPick] = Field(max_length=MAX_GROUP_MEMBERS)
    created_at: str


class UserGroups(LibraryResponse):
    """``GET {U}/groups``: the groups the signed-in person made."""

    model_config = example(groups=[sample(UserGroup)])

    groups: list[UserGroup] = Field(max_length=MAX_PAGE)


class GroupCreate(LibraryWire):
    """``POST {U}/groups``."""

    model_config = example(name='Family', user_ids=[USER_ID])

    name: str = Field(min_length=1, max_length=MAX_GROUP_NAME)
    user_ids: list[str] = Field(default_factory=list, max_length=MAX_GROUP_MEMBERS)


class GroupEdit(LibraryWire):
    """``PATCH {U}/groups/{group_id}``."""

    model_config = example(name='Close family')

    name: str = Field(min_length=1, max_length=MAX_GROUP_NAME)


class GroupMembers(LibraryWire):
    """``PUT {U}/groups/{group_id}/members``: the whole member list; a person added later sees every
    album shared with the group at the next request."""

    model_config = example(user_ids=[USER_ID])

    user_ids: list[str] = Field(max_length=MAX_GROUP_MEMBERS)


# --- email -------------------------------------------------------------------------------


class NotificationPref(LibraryResponse):
    """One kind of email and whether the signed-in person gets it."""

    model_config = example(
        kind='album_shared',
        label='When an album is shared with me',
        help='One email each time someone shares an album with you.',
        email=True,
    )

    kind: NotificationKind
    label: str
    help: str
    email: bool


class NotificationPrefs(LibraryResponse):
    """``GET {U}/notifications``."""

    model_config = example(
        prefs=[sample(NotificationPref)],
        mail_configured=True,
        sentence=None,
    )

    prefs: list[NotificationPref]
    mail_configured: bool = Field(description='False until the server has a mail account.')
    sentence: str | None = Field(
        description='Served: says that no email is sent until a mail account is set.'
    )


class NotificationChange(LibraryWire):
    """One kind of email switched on or off."""

    model_config = example(kind='album_shared', email=False)

    kind: NotificationKind
    email: bool


class NotificationPrefsPut(LibraryWire):
    """``PUT {U}/notifications``: the kinds to change; a kind not named stays as it is."""

    model_config = example(changes=[sample(NotificationChange)])

    changes: list[NotificationChange] = Field(
        min_length=1, max_length=len(get_args(NotificationKind))
    )


class UnsubscribeView(LibraryResponse):
    """``GET /curation/notifications/unsubscribe/{token}``: what the confirmation page asks."""

    model_config = example(
        kind='photos_added',
        label='When photos are added to an album shared with me',
        sentence='Stop emails about photos added to shared albums?',
    )

    kind: NotificationKind
    label: str
    sentence: str


# --- remote access -----------------------------------------------------------------------


class RemoteAccessCheck(LibraryResponse):
    """One check of whether this server can be reached from outside the home network."""

    model_config = example(
        check='public_url',
        state='ok',
        label='Public address',
        sentence='The address links are built from is set.',
        guide_url=None,
    )

    check: RemoteCheckId
    state: RemoteCheckState
    label: str
    sentence: str
    guide_url: str | None = Field(description='Served: a page of the remote-access guide.')


class RemoteAccess(LibraryResponse):
    """``GET /curation/server/remote_access`` (admin)."""

    model_config = example(
        checks=[sample(RemoteAccessCheck)],
        links_ready=True,
        sentence='Links work for anyone who holds them, from wherever this address is reachable.',
    )

    checks: list[RemoteAccessCheck]
    links_ready: bool
    sentence: str


WIRE_MODELS = collect_wire_models(__name__, globals())
