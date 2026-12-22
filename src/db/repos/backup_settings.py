"""The statements that carry the upgrade's imported settings across a restore (``services/backup/restore_settings.py``,
which holds the rules).

Two databases and two sessions, both as the superuser (row security does not bind it): ``live`` is read, the restored
database beside it is written. All are set reads and batched writes over the config tables, bounded by the projects and
their documents, never by photos. The server settings row and the project features are written through their own
repositories.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, cast

from sqlalchemy import func, insert, select, text, tuple_, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.config import (
    ConfigActivation,
    ConfigActivationEvent,
    ConfigDocument,
    ConfigRevision,
    ProjectSettings,
)
from src.db.repos.config_base import AXIS_KIND


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy import Table
    from sqlalchemy.orm import Session

_DOCUMENTS: Final = cast('Table', ConfigDocument.__table__)
_REVISIONS: Final = cast('Table', ConfigRevision.__table__)
_ACTIVATIONS: Final = cast('Table', ConfigActivation.__table__)
_EVENTS: Final = cast('Table', ConfigActivationEvent.__table__)

SERVER_SQL: Final = text(
    "SELECT value FROM deployment_settings WHERE key = 'server_settings' AND updated_by = :by"
)
_KEPT_HERE: Final = {
    'cloned_from_id': None,
    'cloned_from_revision': None,
    'updated_by_user_key': None,
    'created_by_user_key': None,
}
"""Columns of a copied document or revision that name rows or people the restored database may not hold."""


def _rows(session: Session, statement: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in session.execute(statement).mappings()]


def _plain(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{c: _KEPT_HERE.get(c, v) for c, v in row.items()} for row in rows]


# --- what the importer wrote (the live database) ------------------------------------------------------------


def server_value_by(session: Session, by: str) -> dict[str, Any] | None:
    """The server settings document, when ``by`` wrote it last."""
    value = session.execute(SERVER_SQL, {'by': by}).scalar_one_or_none()
    return None if value is None else dict(value)


def features_by(session: Session, by: str) -> dict[uuid.UUID, dict[str, Any]]:
    """Each project's features, where ``by`` wrote its settings row last."""
    found = session.execute(
        select(ProjectSettings.project_id, ProjectSettings.features).where(
            ProjectSettings.updated_by == by, ProjectSettings.features.is_not(None)
        )
    )
    return {row.project_id: dict(row.features) for row in found}


def features_edited(session: Session, by: str) -> set[uuid.UUID]:
    """The projects that have features and whose settings row ``by`` did not write last."""
    found = session.execute(
        select(ProjectSettings.project_id).where(
            ProjectSettings.updated_by != by, ProjectSettings.features.is_not(None)
        )
    )
    return set(found.scalars())


def activations_by(session: Session, by: str, axes: Sequence[str]) -> list[dict[str, Any]]:
    """The newest activation ``by`` made on each project's axis, from the event log (a later change by a person
    leaves it there)."""
    return _rows(
        session,
        select(
            _EVENTS.c.project_id,
            _EVENTS.c.axis,
            _EVENTS.c.to_config_id,
            _EVENTS.c.to_revision,
            _EVENTS.c.reason,
        )
        .where(_EVENTS.c.by == by, _EVENTS.c.axis.in_(axes), _EVENTS.c.to_config_id.is_not(None))
        .distinct(_EVENTS.c.project_id, _EVENTS.c.axis)
        .order_by(_EVENTS.c.project_id, _EVENTS.c.axis, _EVENTS.c.id.desc()),
    )


def revisions_written_by(
    session: Session, by: str, kinds: Sequence[str]
) -> set[tuple[uuid.UUID, int]]:
    """``(document, revision)`` of every revision ``by`` wrote of a document of these kinds."""
    found = session.execute(
        select(_REVISIONS.c.config_id, _REVISIONS.c.revision)
        .join(_DOCUMENTS, _DOCUMENTS.c.id == _REVISIONS.c.config_id)
        .where(_REVISIONS.c.created_by == by, _DOCUMENTS.c.kind.in_(kinds))
    )
    return {(row.config_id, row.revision) for row in found}


# --- the documents of both databases ------------------------------------------------------------------------


def documents(session: Session, ids: Sequence[uuid.UUID]) -> list[dict[str, Any]]:
    """These documents, whole rows, without what only their own database can name."""
    return _plain(_rows(session, select(_DOCUMENTS).where(_DOCUMENTS.c.id.in_(ids))))


def documents_of(
    session: Session, project_ids: Sequence[uuid.UUID], kinds: Sequence[str]
) -> list[dict[str, Any]]:
    return _rows(
        session,
        select(_DOCUMENTS).where(
            _DOCUMENTS.c.project_id.in_(project_ids), _DOCUMENTS.c.kind.in_(kinds)
        ),
    )


def revisions(session: Session, ids: Sequence[uuid.UUID]) -> list[dict[str, Any]]:
    """Every revision of these documents, oldest first."""
    return _plain(
        _rows(
            session,
            select(_REVISIONS)
            .where(_REVISIONS.c.config_id.in_(ids))
            .order_by(_REVISIONS.c.config_id, _REVISIONS.c.revision),
        )
    )


# --- the restored database ----------------------------------------------------------------------------------


def project_ids(session: Session) -> set[uuid.UUID]:
    return set(session.execute(text('SELECT id FROM projects')).scalars())


def active(session: Session) -> dict[tuple[uuid.UUID, str], tuple[uuid.UUID, int]]:
    found = session.execute(
        select(
            _ACTIVATIONS.c.project_id,
            _ACTIVATIONS.c.axis,
            _ACTIVATIONS.c.config_id,
            _ACTIVATIONS.c.revision,
        )
    )
    return {(r.project_id, r.axis): (r.config_id, r.revision) for r in found}


def touched_axes(session: Session) -> set[tuple[uuid.UUID, str]]:
    """The axes a project has ever set, an axis switched off included (it holds an event and no activation)."""
    found = session.execute(select(_EVENTS.c.project_id, _EVENTS.c.axis).distinct())
    return {(r.project_id, r.axis) for r in found}


def insert_documents(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    if rows:
        session.execute(insert(_DOCUMENTS), [dict(r) for r in rows])


def insert_revisions(session: Session, rows: Sequence[Mapping[str, Any]]) -> None:
    if rows:
        session.execute(insert(_REVISIONS), [dict(r) for r in rows])


def set_current_revisions(session: Session, current: Mapping[uuid.UUID, int]) -> None:
    for config_id, revision in current.items():
        session.execute(
            update(_DOCUMENTS).where(_DOCUMENTS.c.id == config_id).values(current_revision=revision)
        )


def put_activations(session: Session, rows: Sequence[Mapping[str, Any]], by: str) -> None:
    """Point each project's axis at the row's document revision and record the event (each row as
    :func:`activations_by` read it)."""
    if not rows:
        return
    held = session.execute(
        select(
            _ACTIVATIONS.c.project_id,
            _ACTIVATIONS.c.axis,
            _ACTIVATIONS.c.config_id,
            _ACTIVATIONS.c.revision,
        ).where(
            tuple_(_ACTIVATIONS.c.project_id, _ACTIVATIONS.c.axis).in_(
                [(r['project_id'], r['axis']) for r in rows]
            )
        )
    )
    before = {(r.project_id, r.axis): (r.config_id, r.revision) for r in held}
    statement = pg_insert(_ACTIVATIONS)
    session.execute(
        statement.on_conflict_do_update(
            index_elements=['project_id', 'axis'],
            set_={
                'config_id': statement.excluded.config_id,
                'revision': statement.excluded.revision,
                'activated_at': func.now(),
                'activated_by': statement.excluded.activated_by,
                'activated_by_user_key': None,
            },
        ),
        [
            {
                'project_id': r['project_id'],
                'axis': r['axis'],
                'kind': AXIS_KIND[r['axis']],
                'config_id': r['to_config_id'],
                'revision': r['to_revision'],
                'activated_by': by,
                'activated_by_user_key': None,
            }
            for r in rows
        ],
    )
    session.execute(
        insert(_EVENTS),
        [
            {
                'project_id': r['project_id'],
                'axis': r['axis'],
                'from_config_id': before.get((r['project_id'], r['axis']), (None, None))[0],
                'from_revision': before.get((r['project_id'], r['axis']), (None, None))[1],
                'to_config_id': r['to_config_id'],
                'to_revision': r['to_revision'],
                'reason': r['reason'],
                'by': by,
            }
            for r in rows
        ],
    )
