"""Carry the values of moved environment variables into the app, once.

The upgrade collects the values of every moved name into one file (``scripts/lib/retired_env.sh``); this reads them
and writes each where the app has no value yet. It never overwrites: a section an administrator saved, or an earlier
import wrote, is kept as it is. A value the field's model refuses stops the import before anything is written, with
the variable named. Only names are ever returned or printed, never a value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from pydantic import ValidationError

from src.config.env import EnvError
from src.db.repos import server_settings as repo
from src.db.repos.config_base import RevisionConflictError
from src.schemas.curation.admin_settings import (
    EmailSettings,
    ExportSettings,
    PhoneSettings,
    SignInSettings,
    VideoSettings,
)
from src.services.settings_import import project_features
from src.services.settings_import.registry import (
    ProjectField,
    ServerField,
    handlers as registered,
    read_value,
)


if TYPE_CHECKING:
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
    """Names no card registered a handler for."""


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


def _check(section: str, names: Mapping[str, ServerField], values: Mapping[str, str]) -> BaseModel:
    """The section built from the imported fields over the defaults, or :class:`ImportRefusedError`."""
    by_field = {h.field: n for n, h in names.items()}
    try:
        return MODELS[section].model_validate(_section_input(section, names, values))
    except ValidationError as exc:
        problems: list[tuple[tuple[str, ...], str]] = []
        for error in exc.errors(include_input=False, include_url=False):
            loc = error['loc']
            owner = (by_field[str(loc[0])],) if loc and str(loc[0]) in by_field else tuple(names)
            problems.append((owner, error['msg']))
        raise ImportRefusedError(problems) from None
    except (ValueError, TypeError):
        raise ImportRefusedError([(tuple(names), 'a value cannot be read')]) from None


def import_values(
    session: Session, values: Mapping[str, str], *, handlers: Mapping[str, Handler] | None = None
) -> Report:
    """Write every section the values reach and the app has no value for yet; the caller's transaction commits.

    ``session`` is inside a deployment transaction. The values are checked first, all of them, so a refusal leaves
    the database as it was."""
    chosen = registered() if handlers is None else handlers
    report = Report(unhandled=sorted(n for n in values if n not in chosen and values[n].strip()))
    by_section = _wanted(values, chosen)
    problems: list[tuple[tuple[str, ...], str]] = []
    built: dict[str, BaseModel] = {}
    for section, names in by_section.items():
        try:
            built[section] = _check(section, names, values)
        except ImportRefusedError as exc:
            problems.extend(exc.problems)
    try:
        features = project_features.document_of(values, chosen)
    except project_features.FeaturesRefusedError as exc:
        problems.extend(exc.problems)
        features = None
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
    if features is not None:
        project_names = sorted(
            n
            for n, h in chosen.items()
            if isinstance(h, ProjectField) and values.get(n, '').strip()
        )
        wrote = project_features.write_to_projects(session, features)
        (report.imported if wrote else report.kept).extend(project_names)
    return report
