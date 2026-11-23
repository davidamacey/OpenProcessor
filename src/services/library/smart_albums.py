"""Saved rules: the served rule schema, smart albums and saved searches, and the preview of a rule.

The rule fields are the rows the families of :mod:`src.db.queries.library_filter` serve
(``rule_fields``); a rule is checked against them by :func:`src.domain.library_rules.validate_rule`
before it is stored or run, and :func:`check_rule` turns a fault into ``422 rule_invalid`` with its
JSON path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.project_context import project_api_base
from src.db.queries.library_filter import rule_fields
from src.domain.library_rules import MAX_CONDITIONS, MAX_DEPTH, RULE_VERSION, validate_rule
from src.schemas.curation.library_rules import RuleFieldSpec, RuleSchema


if TYPE_CHECKING:
    from src.schemas.curation.library_rules import LibraryRule


def rule_schema() -> RuleSchema:
    """The fields of ``library_rule/1`` the bound library serves, their operators and editors, where
    the choices of each value come from (the facet of the same name), and the limits."""
    library = f'{project_api_base()}/library'
    return RuleSchema(
        version=RULE_VERSION,
        fields=[
            RuleFieldSpec(
                field=row.field,
                label=row.label,
                value_kind=row.value_kind,
                operators=list(row.operators),
                value_source_url=f'{library}/facets?fields={row.field}' if row.facet else None,
            )
            for row in rule_fields().values()
        ],
        max_depth=MAX_DEPTH,
        max_conditions=MAX_CONDITIONS,
    )


def check_rule(rule: LibraryRule, kind: str) -> dict[str, Any]:
    """The plain form of ``rule`` once it follows the served schema for a row of ``kind``.

    Raises:
        RuleError: the first fault with its JSON path (``422 rule_invalid``).
    """
    plain: dict[str, Any] = rule.model_dump(mode='json')
    validate_rule(plain, rule_fields(), kind=kind)
    return plain


__all__ = ['check_rule', 'rule_schema']
