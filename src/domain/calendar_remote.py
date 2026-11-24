"""A calendar as the provider lists it: what a sign-in stores as a source of an account."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RemoteCalendar:
    """One calendar of a connected account. ``primary`` marks the account's own calendar, whose id is
    the account's address."""

    external_id: str
    title: str
    time_zone: str
    primary: bool
