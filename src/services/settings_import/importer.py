"""Carry the values of moved environment variables into the app, once.

The upgrade collects the values of every moved name into one file (``scripts/lib/retired_env.sh``); this reads them
and writes each where the app has no value yet. It never overwrites: a section an administrator saved, or an earlier
import wrote, is kept as it is. A value the field's model refuses stops the import before anything is written, with
the variable named. Only names are ever returned or printed, never a value.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final

from pydantic import ValidationError

from src.config.env import EnvError
from src.db.repos import projects as projects_repo, server_settings as repo
from src.db.repos.config_base import RevisionConflictError
from src.schemas.curation.admin_settings import (
    EmailSettings,
    ExportSettings,
    ModelSettings,
    PhoneSettings,
    SignInSettings,
    VideoSettings,
)
from src.services.settings_import import profile_documents, project_documents, project_features
from src.services.settings_import.registry import (
    ProfileDocument,
    ProjectField,
    ServerField,
    handlers as registered,
    read_value,
)


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from pydantic import BaseModel
    from sqlalchemy.orm import Session

    from src.services.settings_import.registry import Handler

MODELS: Final[dict[str, type[BaseModel]]] = {
    'sign_in': SignInSettings,
    'email': EmailSettings,
    'phones': PhoneSettings,
    'videos': VideoSettings,
    'exports': ExportSettings,
    'models': ModelSettings,
}
ATTEMPTS: Final = 3
"""A write that meets another writer reads again and decides again, this many times."""
IMPORTED_BY: Final = 'settings_import'


class ImportRefusedError(Exception):
    """Nothing was written: ``problems`` is ``(variable names, why)`` for each refusal."""

    def __init__(self, problems: list[tuple[tuple[str, ...], str]]) -> None:
        self.problems = problems
        super().__init__('; '.join(f'{", ".join(names)}: {why}' for names, why in problems))


@dataclass
class Report:
    imported: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    """Names whose value the app already had (never overwritten)."""
    unhandled: list[str] = field(default_factory=list)
    """Names no card registered a handler for, and ``OP_REGION_DETECTION_`` names that are no profile field."""
    no_profile: list[str] = field(default_factory=list)
    """Item text names set while no project had a region profile to hold them (their value is the default)."""


def _wanted(
    values: Mapping[str, str], handlers: Mapping[str, Handler]
) -> dict[str, dict[str, ServerField]]:
    """``{section: {variable: handler}}`` of the non-blank values with a handler; a blank value is an unset one."""
    by_section: dict[str, dict[str, ServerField]] = {}
    for name in sorted(values):
        handler = handlers.get(name)
        if not isinstance(handler, ServerField) or not values[name].strip():
            continue
        by_section.setdefault(handler.section, {})[name] = handler
    return by_section


def _section_input(
    section: str, names: Mapping[str, ServerField], values: Mapping[str, str]
) -> dict[str, Any]:
    """The field values of a section, each read as the start read it; :class:`ImportRefusedError` naming the
    variables the reader refuses, with the reason and never the value."""
    out: dict[str, Any] = {}
    problems: list[tuple[tuple[str, ...], str]] = []
    for name, handler in names.items():
        try:
            out[handler.field] = read_value(name, handler, MODELS[section], values[name])
        except EnvError as exc:
            problems.append(((name,), exc.why))
    if problems:
        raise ImportRefusedError(problems)
    return out


def _owner(
    error_loc: tuple[int | str, ...],
    msg: str,
    names: Mapping[str, ServerField],
    fields: Mapping[str, str],
) -> tuple[str, ...]:
    """The variables a refusal names: the field's own, or for a rule across fields the ones given plus the variable
    of the field the sentence leads with ("sender: must be set when a host is" names ``OP_SMTP_FROM``, the one to
    add, not only the host that was given)."""
    by_field = {h.field: n for n, h in names.items()}
    if error_loc and str(error_loc[0]) in by_field:
        return (by_field[str(error_loc[0])],)
    lead = fields.get(msg.removeprefix('Value error, ').partition(':')[0])
    return (*names, lead) if lead is not None and lead not in names else tuple(names)


def _check(
    section: str,
    names: Mapping[str, ServerField],
    values: Mapping[str, str],
    fields: Mapping[str, str],
) -> BaseModel:
    """The section built from the imported fields over the defaults, or :class:`ImportRefusedError`. ``fields``
    maps each field of the section to its variable, given or not."""
    try:
        return MODELS[section].model_validate(_section_input(section, names, values))
    except ValidationError as exc:
        problems = [
            (_owner(error['loc'], error['msg'], names, fields), error['msg'])
            for error in exc.errors(include_input=False, include_url=False)
        ]
        raise ImportRefusedError(problems) from None
    except (ValueError, TypeError):
        raise ImportRefusedError([(tuple(names), 'a value cannot be read')]) from None


def _documents(
    values: Mapping[str, str], chosen: Mapping[str, Handler], region: bool, report: Report
) -> profile_documents.Documents | None:
    """The region profile and pack documents the handled values ask for, or ``None`` when they ask for none. A name
    that is no profile field, or an item text value with no profile to hold it, goes on the report."""
    kinds = {h.kind for h in chosen.values() if isinstance(h, ProfileDocument)}
    handled = {
        n: v
        for n, v in values.items()
        if (n in chosen and isinstance(chosen[n], ProfileDocument))
        or (region and n.startswith(profile_documents.REGION_PREFIX))
    }
    if not handled:
        return None
    documents = profile_documents.documents_of(handled)
    report.unhandled = sorted([*report.unhandled, *documents.unknown])
    if 'region_profile' not in kinds:
        documents = replace(documents, profile=None, item_text={})
    return (
        documents
        if documents.profile is not None or documents.packs or documents.item_text
        else None
    )


def _write_documents(
    plans: list[tuple[uuid.UUID, project_documents.Plan]],
    documents: profile_documents.Documents,
    report: Report,
) -> None:
    """Write the planned documents; the names go on the report as imported or kept (item text no project could hold
    goes on ``no_profile``)."""
    wrote = project_documents.write_plans(plans)
    held = any(plan.holds_profile for _, plan in plans)
    names = [*documents.profile_names, *documents.pack_names]
    if documents.profile is None and not held:
        report.no_profile.extend(documents.item_text_names)
        names = [n for n in names if n not in documents.item_text_names]
    (report.imported if wrote else report.kept).extend(names)


def import_values(
    session: Session,
    values: Mapping[str, str],
    *,
    handlers: Mapping[str, Handler] | None = None,
    strict: bool = False,
) -> Report:
    """Write every section the values reach and the app has no value for yet; the caller's transaction commits.

    ``session`` is inside a deployment transaction. The values are checked first, all of them, and every project
    is read to decide what it takes (``strict`` refuses a name with no handler here too), so a refusal leaves the
    database as it was. The documents of each project are written in a transaction of their own, after the
    sections: a failure there leaves the projects written so far, and a rerun finishes the rest (it never
    overwrites)."""
    chosen = registered() if handlers is None else handlers
    region = any(
        isinstance(h, ProfileDocument) and h.kind == 'region_profile' for h in chosen.values()
    )
    report = Report(
        unhandled=sorted(
            n
            for n in values
            if n not in chosen
            and values[n].strip()
            and not (region and n.startswith(profile_documents.REGION_PREFIX))
        )
    )
    by_section = _wanted(values, chosen)
    problems: list[tuple[tuple[str, ...], str]] = []
    built: dict[str, BaseModel] = {}
    for section, names in by_section.items():
        try:
            fields = {
                h.field: n
                for n, h in chosen.items()
                if isinstance(h, ServerField) and h.section == section
            }
            built[section] = _check(section, names, values, fields)
        except ImportRefusedError as exc:
            problems.extend(exc.problems)
    try:
        features = project_features.document_of(values, chosen)
    except project_features.FeaturesRefusedError as exc:
        problems.extend(exc.problems)
        features = None
    plans: list[tuple[uuid.UUID, project_documents.Plan]] = []
    try:
        documents = _documents(values, chosen, region, report)
    except profile_documents.DocumentsRefusedError as exc:
        problems.extend(exc.problems)
        documents = None
    if documents is not None and not problems:
        plans, planned = project_documents.plan_projects(
            [p.id for p in projects_repo.list_projects_sync(session)], documents
        )
        problems.extend(planned)
    if strict and report.unhandled:
        problems.append((tuple(report.unhandled), 'no handler: nothing imported'))
    if problems:
        raise ImportRefusedError(problems)
    written: set[str] = set()
    for _ in range(ATTEMPTS):
        stored = repo.read_sync(session)
        document = dict(stored.value) if stored else {}
        written = {s for s in built if s not in document}
        if not written:
            break
        document.update({s: built[s].model_dump(mode='json') for s in written})
        try:
            repo.write_sync(
                session,
                document,
                expected_revision=repo.NO_ROW if stored is None else stored.revision,
                by=IMPORTED_BY,
            )
        except RevisionConflictError:
            continue
        break
    else:
        msg = 'the server settings kept changing while they were being imported'
        raise ImportRefusedError([(tuple(n for ns in by_section.values() for n in ns), msg)])
    for section, names in by_section.items():
        (report.imported if section in written else report.kept).extend(sorted(names))
    if documents is not None:
        _write_documents(plans, documents, report)
    if features is not None:
        project_names = sorted(
            n
            for n, h in chosen.items()
            if isinstance(h, ProjectField) and values.get(n, '').strip()
        )
        wrote = project_features.write_to_projects(session, features)
        (report.imported if wrote else report.kept).extend(project_names)
    return report
