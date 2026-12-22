"""Carry the settings the upgrade imported onto a restored copy that is older than them.

The upgrade to 0.8.0 imports the values that left ``.env`` (server settings, project features, region profiles, prompt
packs) into the live database once and deletes the import file (``scripts/lib/settings_import.sh``). A restore point
taken before that holds none of them, so restoring it would leave those settings at their defaults. The prepare
(``LiveDeps.seed``) calls :func:`copy_imported_settings` for a point whose schema revision is older than
``0104_project_features``, the last revision the import needs.

Only what the importer wrote (``IMPORTED_BY``) is carried, and only what the copy lacks:

- **Server settings**: the live document's sections the copy has none of, when the importer wrote the row last.
- **Project features**: a project of the copy with none, when the importer wrote its settings row last.
- **Region profiles and prompt packs**: a document the copy has no one of that name for, with its revisions up to the
  last one the importer wrote or activated; on a document the copy holds, the importer's later revisions, as long as
  each keeps every value the copy's holds (the item text values it added).
- **Activations**: the importer's choice on an axis the project never set, or the move to its added revision. An axis
  the copy activated otherwise, or switched off, stays.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, Final

from alembic.script import ScriptDirectory

from src.db.repos import backup_settings as repo, server_settings, settings as settings_repo
from src.db.schema_check import MIGRATIONS_DIR
from src.services.settings_import.importer import IMPORTED_BY
from src.services.settings_import.profile_documents import PACK_AXIS, PROFILE_AXIS
from src.services.settings_import.project_documents import PACK_KIND, PROFILE_KIND


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.orm import Session

FIRST_WITH_SETTINGS: Final = '0104_project_features'
"""The revision that added the project features, the newest column the import writes."""
KINDS: Final = (PROFILE_KIND, PACK_KIND)
AXES: Final = (PROFILE_AXIS, PACK_AXIS)


@cache
def _older_revisions() -> frozenset[str]:
    script = ScriptDirectory(str(MIGRATIONS_DIR))
    return frozenset(
        str(s.revision) for s in script.iterate_revisions(FIRST_WITH_SETTINGS, 'base')
    ) - {FIRST_WITH_SETTINGS}


def predates_settings(schema_revision: str) -> bool:
    """Whether a dump of this schema revision was taken before the settings moved into the database."""
    return schema_revision in _older_revisions()


@dataclass(frozen=True)
class Imported:
    """What the live database holds from the importer."""

    server: Mapping[str, Any] | None
    features: Mapping[uuid.UUID, Mapping[str, Any]]
    documents: Sequence[Mapping[str, Any]]
    revisions: Sequence[Mapping[str, Any]]
    importer_revisions: set[tuple[uuid.UUID, int]]
    activations: Sequence[Mapping[str, Any]]
    features_edited: Collection[uuid.UUID] = ()
    """Projects whose features a person saved after the import: they are not carried."""


@dataclass(frozen=True)
class Held:
    """What the restored copy holds."""

    server: server_settings.Stored | None
    projects: set[uuid.UUID]
    documents: Sequence[Mapping[str, Any]]
    revisions: Sequence[Mapping[str, Any]]
    active: Mapping[tuple[uuid.UUID, str], tuple[uuid.UUID, int]]
    touched: set[tuple[uuid.UUID, str]]


@dataclass(frozen=True)
class Writes:
    server: dict[str, Any] | None
    features: dict[uuid.UUID, Mapping[str, Any]]
    documents: list[dict[str, Any]]
    revisions: list[dict[str, Any]]
    current_revisions: dict[uuid.UUID, int]
    activations: list[dict[str, Any]]
    features_not_carried: int = 0


def _server(imported: Imported, held: Held) -> dict[str, Any] | None:
    have = {} if held.server is None else held.server.value
    missing = {k: v for k, v in (imported.server or {}).items() if k not in have}
    return {**have, **missing} if missing else None


def _keeps(body: Mapping[str, Any], later: Mapping[str, Any]) -> bool:
    """Whether ``later`` holds every value ``body`` does (a revision that only adds)."""
    return all(k in later and later[k] == v for k, v in body.items())


def _documents(
    imported: Imported, held: Held
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[uuid.UUID, int]]:
    """The documents and revisions the copy takes, and the current revision of those it held."""
    by_name = {(d['project_id'], d['kind'], d['name']): d for d in held.documents}
    bodies = {(r['config_id'], r['revision']): r['body'] for r in held.revisions}
    chosen = imported.importer_revisions | {
        (a['to_config_id'], a['to_revision']) for a in imported.activations
    }
    documents: list[dict[str, Any]] = []
    revisions: list[dict[str, Any]] = []
    current: dict[uuid.UUID, int] = {}
    for document in imported.documents:
        project, config_id = document['project_id'], document['id']
        own = [r for r in imported.revisions if r['config_id'] == config_id]
        wanted = [r['revision'] for r in own if (config_id, r['revision']) in chosen]
        if project not in held.projects or not wanted:
            continue
        there = by_name.get((project, document['kind'], document['name']))
        if there is None:
            documents.append({**document, 'current_revision': max(wanted)})
            revisions.extend(dict(r) for r in own if r['revision'] <= max(wanted))
            continue
        if there['id'] != config_id:
            continue
        last = there['current_revision']
        body = bodies[config_id, last]
        for revision in own:
            number = revision['revision']
            if number <= last or (config_id, number) not in imported.importer_revisions:
                continue
            if not _keeps(body, revision['body']):
                break
            revisions.append(dict(revision))
            current[config_id] = number
            body = revision['body']
    return documents, revisions, current


def _activations(
    imported: Imported, held: Held, added: set[tuple[uuid.UUID, int]]
) -> list[dict[str, Any]]:
    """The importer's activations the copy takes; ``added`` are the revisions it takes."""
    present = added | {(r['config_id'], r['revision']) for r in held.revisions}
    taken: list[dict[str, Any]] = []
    for activation in imported.activations:
        axis = (activation['project_id'], activation['axis'])
        config_id, revision = activation['to_config_id'], activation['to_revision']
        was = held.active.get(axis)
        if activation['project_id'] not in held.projects:
            continue
        unset = was is None and axis not in held.touched
        moved_on = was is not None and was[0] == config_id and was[1] < revision
        if (unset and (config_id, revision) in present) or (
            moved_on and (config_id, revision) in added
        ):
            taken.append(dict(activation))
    return taken


def plan(imported: Imported, held: Held) -> Writes:
    """What the copy takes; no I/O."""
    documents, revisions, current = _documents(imported, held)
    added = {(r['config_id'], r['revision']) for r in revisions}
    return Writes(
        server=_server(imported, held),
        features={p: f for p, f in imported.features.items() if p in held.projects},
        documents=documents,
        revisions=revisions,
        current_revisions=current,
        activations=_activations(imported, held, added),
        features_not_carried=len(set(imported.features_edited) & held.projects),
    )


def _imported(live: Session) -> Imported:
    importer_revisions = repo.revisions_written_by(live, IMPORTED_BY, KINDS)
    activations = repo.activations_by(live, IMPORTED_BY, AXES)
    ids = sorted({c for c, _ in importer_revisions} | {a['to_config_id'] for a in activations})
    return Imported(
        server=repo.server_value_by(live, IMPORTED_BY),
        features=repo.features_by(live, IMPORTED_BY),
        features_edited=repo.features_edited(live, IMPORTED_BY),
        documents=repo.documents(live, ids),
        revisions=repo.revisions(live, ids),
        importer_revisions=importer_revisions,
        activations=activations,
    )


def _held(restored: Session) -> Held:
    projects = repo.project_ids(restored)
    found = repo.documents_of(restored, sorted(projects), KINDS)
    return Held(
        server=server_settings.read_sync(restored),
        projects=projects,
        documents=found,
        revisions=repo.revisions(restored, [d['id'] for d in found]),
        active=repo.active(restored),
        touched=repo.touched_axes(restored),
    )


def copy_imported_settings(live: Session, restored: Session) -> dict[str, int]:
    """Write onto the restored copy what the importer wrote and it lacks (``live`` read only, ``restored`` in its
    own transaction, which the caller commits). How much of each was written, for the restore's row."""
    held = _held(restored)
    writes = plan(_imported(live), held)
    if writes.server is not None:
        server_settings.write_sync(
            restored,
            writes.server,
            expected_revision=server_settings.NO_ROW
            if held.server is None
            else held.server.revision,
            by=IMPORTED_BY,
        )
    features = sum(
        settings_repo.put_features_if_unset_sync(restored, project, document, by=IMPORTED_BY)
        for project, document in writes.features.items()
    )
    repo.insert_documents(restored, writes.documents)
    repo.insert_revisions(restored, writes.revisions)
    repo.set_current_revisions(restored, writes.current_revisions)
    repo.put_activations(restored, writes.activations, IMPORTED_BY)
    return {
        'server': int(writes.server is not None),
        'features': features,
        'documents': len(writes.documents),
        'activations': len(writes.activations),
        'features_not_carried': writes.features_not_carried,
    }
