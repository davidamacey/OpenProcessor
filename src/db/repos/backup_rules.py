"""What a library's keep-out rules cover, read in one of the two sessions of a restore.

The rules are tested with the statements the share read path uses (``ExclusionSql``), so what is covered here is
what a share leaves out. The sessions are the superuser's and blocking, so the scope the statements need is read
here for the rules alone: the location policy and the classes. ``src/services/backup/restore_visibility.py`` holds
what is done with the answer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import select, text

from src.db.models.classes import ProjectClass
from src.db.models.config import ProjectSettings
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter.exclusions import (
    ExclusionSql,
    active_rule,
    covered_photos_sql,
    subset_sql,
)
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos.backup_accounts import PAGE
from src.db.repos.item_reads import class_family, live_class_ids
from src.domain.location_policy import DEFAULT_LOCATION_POLICY
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterator, Mapping, Sequence

    from sqlalchemy.orm import Session

_BIND: Final = text("SELECT op_bind_scope('project', CAST(:project AS uuid), 'system', NULL, NULL)")
"""The word search (``op_photos_matching``) reads the bound project, whoever asks, and nothing without one."""


def bind_library(
    session: Session, project: uuid.UUID, class_names: Sequence[str] = ()
) -> LibraryScope:
    """Bind ``project`` for the rest of the transaction; the scope its rules are tested in, with the family of each
    of ``class_names``."""
    session.execute(_BIND, {'project': project})
    policy = session.execute(
        select(ProjectSettings.location_policy).where(ProjectSettings.project_id == project)
    ).scalar()
    families: dict[str, tuple[int, ...]] = {}
    names: dict[int, str] = {}
    if class_names:
        classes = session.execute(
            select(
                ProjectClass.class_id,
                ProjectClass.name,
                ProjectClass.name_key,
                ProjectClass.merged_into,
                ProjectClass.deprecated,
            ).where(ProjectClass.project_id == project)
        ).all()
        live = live_class_ids(classes)
        names = {c.class_id: c.name for c in classes}
        for name in class_names:
            root = live.get(normalize_class_name(name))
            families[name] = () if root is None else class_family(classes, {root})
    return LibraryScope(
        project_id=project,
        location_policy=policy or DEFAULT_LOCATION_POLICY,
        class_families=families,
        class_family_names={
            name: tuple(sorted({names[c] for c in family})) for name, family in families.items()
        },
    )


def covered_photo_pages(
    session: Session, scope: LibraryScope, rule: Mapping[str, Any]
) -> Iterator[list[dict[str, Any]]]:
    """The photos ``rule`` (a row of ``rule_rows``, not of a person or an album) covers. One statement, read from a
    cursor of the server: a page asked again would test the photos before it again. The LIMIT keeps the read of
    ``photos`` one probe a photo: the planner guesses far too many for a yearly date and would scan the table.

    A stored rule whose subject no longer reads covers none here: a share refuses every read of its library while
    such a rule stands."""
    b = Binder()
    try:
        covered = covered_photos_sql([active_rule(rule, {})], scope, b)
    except ValueError:
        return
    statement = (
        'SELECT p.photo_key, p.project_id, p.image_id '  # nosec B608  a built statement; its values are bound
        f'FROM ({covered}) c CROSS JOIN LATERAL (SELECT x.photo_key, x.project_id, x.image_id FROM photos x '
        'WHERE x.photo_key = c.photo_key LIMIT 1) p'
    )
    found = session.execute(text(statement), b.params, execution_options={'yield_per': PAGE})
    for page in found.mappings().partitions():
        yield [dict(row) for row in page]


def not_covered(
    session: Session, scope: LibraryScope, rule: Mapping[str, Any], photo_keys: Sequence[int]
) -> set[int]:
    """Those of ``photo_keys`` that ``rule`` leaves alone (the primary key of ``photo_state``)."""
    if not photo_keys:
        return set()
    b = Binder()
    test = f'NOT {ExclusionSql(scope, b).excluded([active_rule(rule, {})])}'
    params = {**b.params, 'keys': list(photo_keys)}
    return set(session.execute(text(subset_sql([test])), params).scalars())
