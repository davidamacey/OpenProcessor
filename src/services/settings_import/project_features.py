"""The import of the project-wide names (plan 25 card E8): the 0.7.0 environment values become the features of every
project that has none yet.

``OP_SCORES_ENABLED`` and ``OP_SCORES_SHADOW`` together make the one ``scores`` choice (off, shadow, on); the term
lists were comma lists; the probe's confidence floor was a number. Each is read as the start read it, then the
document is validated whole by :class:`~src.schemas.curation.project_features.ProjectFeatures`, so a value the model
refuses stops the import with the variable named and nothing is written. A project that already saved its features is
never changed (:func:`~src.db.repos.settings.put_features_if_unset_sync` writes only where ``features`` is NULL). Names
only are ever returned, never a value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from src.config.env import parse_bool, parse_float
from src.db.repos import projects as projects_repo, settings as settings_repo
from src.db.session import sync_project_tx, sync_session_factory
from src.schemas.curation.project_features import ProjectFeatures
from src.services.settings_import.registry import ProjectField


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sqlalchemy.orm import Session

SCORES_ENABLED = 'OP_SCORES_ENABLED'
SCORES_SHADOW = 'OP_SCORES_SHADOW'
IMPORTED_BY = 'settings_import'


class FeaturesRefusedError(Exception):
    """Nothing was written: ``problems`` is ``(variable names, why)`` for each refusal."""

    def __init__(self, problems: list[tuple[tuple[str, ...], str]]) -> None:
        self.problems = problems
        super().__init__('; '.join(f'{", ".join(n)}: {why}' for n, why in problems))


def _terms(raw: str) -> list[str]:
    return [t for t in (part.strip() for part in raw.split(',')) if t]


def _scores(values: Mapping[str, str]) -> str:
    """``off`` unless the feature was enabled; ``shadow`` while the shadow switch is also set (the 0.7.0 rule)."""
    enabled = bool(values.get(SCORES_ENABLED, '').strip()) and parse_bool(
        SCORES_ENABLED, values[SCORES_ENABLED].strip()
    )
    shadow = bool(values.get(SCORES_SHADOW, '').strip()) and parse_bool(
        SCORES_SHADOW, values[SCORES_SHADOW].strip()
    )
    if not enabled:
        return 'off'
    return 'shadow' if shadow else 'on'


def _field_value(name: str, field: str, raw: str) -> Any:
    if field in {'semantic_search', 'viz_projection', 'select_diverse'}:
        return parse_bool(name, raw)
    if field in {'generic_terms', 'non_object_terms'}:
        return _terms(raw)
    return parse_float(name, raw)


def document_of(values: Mapping[str, str], handlers: Mapping[str, Any]) -> dict[str, Any] | None:
    """The features document the values name (every field a value did not name keeps its default), or ``None`` when
    none of the names is set. :class:`FeaturesRefusedError` naming the variables the reader or the model refuses."""
    names = {
        n: h.field
        for n, h in sorted(handlers.items())
        if isinstance(h, ProjectField) and values.get(n, '').strip()
    }
    if not names:
        return None
    fields: dict[str, Any] = {}
    problems: list[tuple[tuple[str, ...], str]] = []
    by_field: dict[str, list[str]] = {}
    for name, field in names.items():
        by_field.setdefault(field, []).append(name)
        if field == 'scores':
            continue
        try:
            fields[field] = _field_value(name, field, values[name].strip())
        except ValueError as exc:
            problems.append(((name,), getattr(exc, 'why', 'a value cannot be read')))
    if 'scores' in by_field:
        try:
            fields['scores'] = _scores(values)
        except ValueError as exc:
            problems.append(
                (tuple(by_field['scores']), getattr(exc, 'why', 'a value cannot be read'))
            )
    if problems:
        raise FeaturesRefusedError(problems)
    try:
        return ProjectFeatures.model_validate(fields).model_dump(mode='json')
    except ValidationError as exc:
        for error in exc.errors(include_input=False, include_url=False):
            loc = str(error['loc'][0]) if error['loc'] else ''
            problems.append((tuple(by_field.get(loc, names)), error['msg']))
        raise FeaturesRefusedError(problems) from None


def write_to_projects(session: Session, document: Mapping[str, Any]) -> bool:
    """Store ``document`` in every project that has no features yet, each in its own project transaction; ``True``
    when at least one project took it. ``session`` is the caller's deployment transaction, read for the project list."""
    wrote = False
    for project in projects_repo.list_projects_sync(session):
        with sync_session_factory()() as own, sync_project_tx(own, project.id):
            wrote |= settings_repo.put_features_if_unset_sync(
                own, project.id, document, by=IMPORTED_BY
            )
    return wrote
