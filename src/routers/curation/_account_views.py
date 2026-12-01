"""Wire views of accounts: sessions and the audit log, shared by the account and the admin routes.

One copy of how a session row and an audit row become the served models: the words come from
``src.domain.account_words`` and the device label from ``src.services.accounts.devices``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.domain.access import AUDIT_KINDS
from src.domain.account_words import (
    AUDIT_ABOUT,
    AUDIT_ABOUT_BY,
    AUDIT_BY,
    AUDIT_KIND_LABELS,
    AUDIT_OUTCOME_LABELS,
    AUDIT_PLAIN,
    AUTH_METHOD_LABELS,
    SESSION_STATE_LABELS,
)
from src.routers.curation.auth import _iso
from src.schemas.curation.accounts import (
    AuditEventView,
    AuditPage,
    LabelledChoice,
    SessionPage,
    SessionView,
)
from src.services.accounts.devices import device_label


if TYPE_CHECKING:
    import uuid

    from src.domain.account_records import AuditRow, SessionRow
    from src.services.accounts.account import Page


def stamp(moment: object) -> str:
    text = _iso(moment)  # type: ignore[arg-type]
    return text or ''


def session_page(page: Page[SessionRow], current_id: uuid.UUID | None) -> SessionPage:
    """The sessions of a person; ``current_id`` marks the one this request is made on (none for an admin)."""
    views = []
    for row in page.rows:
        current = row.id == current_id
        state = 'current' if current else 'active'
        views.append(
            SessionView(
                session_id=str(row.id),
                current=current,
                state=state,
                state_label=SESSION_STATE_LABELS[state],
                auth_method=row.auth_method,
                auth_method_label=AUTH_METHOD_LABELS[row.auth_method],
                device=device_label(row.user_agent),
                address=row.ip,
                created_at=stamp(row.created_at),
                last_seen_at=stamp(row.last_seen_at),
                expires_at=stamp(row.expires_at),
                revoked_at=None,
                revoked_label=None,
            )
        )
    return SessionPage(sessions=views, next_cursor=page.next_cursor)


def _summary(row: AuditRow, label: str, *, name_subject: bool) -> str:
    by_other = row.actor_name is not None and row.actor_user_id != row.subject_user_id
    if name_subject and row.subject_name is not None:
        if by_other:
            return AUDIT_ABOUT_BY.format(what=label, who=row.subject_name, actor=row.actor_name)
        return AUDIT_ABOUT.format(what=label, who=row.subject_name)
    if by_other:
        return AUDIT_BY.format(what=label, who=row.actor_name)
    return AUDIT_PLAIN.format(what=label)


def audit_page(page: Page[AuditRow], *, name_subject: bool) -> AuditPage:
    """The log's rows with the people's current names; ``name_subject`` is true in the administrator's log,
    where the person each row is about is not the reader."""
    events = []
    for row in page.rows:
        label = AUDIT_KIND_LABELS[row.kind]
        events.append(
            AuditEventView(
                event_id=str(row.id),
                at=stamp(row.at),
                kind=row.kind,
                kind_label=label,
                outcome=row.outcome,
                outcome_label=AUDIT_OUTCOME_LABELS[row.outcome],
                actor_user_id=None if row.actor_user_id is None else str(row.actor_user_id),
                actor_name=row.actor_name,
                subject_user_id=None if row.subject_user_id is None else str(row.subject_user_id),
                subject_name=row.subject_name,
                project_id=None if row.project_id is None else str(row.project_id),
                address=row.ip,
                device=device_label(row.user_agent),
                summary=_summary(row, label, name_subject=name_subject),
                detail=row.detail,
            )
        )
    options = [LabelledChoice(value=kind, label=AUDIT_KIND_LABELS[kind]) for kind in AUDIT_KINDS]
    return AuditPage(events=events, kind_options=options, next_cursor=page.next_cursor)
