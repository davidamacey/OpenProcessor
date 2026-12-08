"""New-class proposals: the one selection, and the served term rules.

``GET /review/new_class_proposals`` (the queue),
``GET /review/new_class_proposals/summary`` (the proposed names) and
``POST /review/new_class_proposals/resolve`` (bulk-resolve a name) all
select the queue by the same filter (``ItemFilter(review_tab=PROPOSAL_TAB)`` with the browse
visibility), so the summary's total equals the queue's total and a term's count equals what a
resolve for it matches.

A proposed name is not always a class worth creating. :func:`classify_term`
flags three kinds, from rules that are served back to the client
(:meth:`ProposalTermRules.to_wire`) and never hardcode a vocabulary:

* ``existing_class`` — the name already is an active registry class (map
  to it instead of creating a duplicate);
* ``generic_parent`` — the whole name is a configured generic term
  (``OP_NEW_CLASS_GENERIC_TERMS``) or the name of a registry group (or
  one ``-``-separated part of one), i.e. a parent of existing classes;
* ``non_object`` — the name, or one ``_``-separated token of it, is a
  configured non-object term (``OP_NEW_CLASS_NON_OBJECT_TERMS``: blur,
  empty scene, ...).

Generic terms match whole names only, so a specific kind of a generic
thing (``sports_car`` under a generic ``car``) stays a proposal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.env import env_str
from src.config.project_context import project_api_base
from src.db.queries.item_filter import item_filter_sql, visibility_clauses
from src.db.repos import photo_reads, raw_labels
from src.db.repos.item_reads import resolve_scope
from src.db.repos.review_counts import tab_totals
from src.db.session import project_tx
from src.domain.item_filter import ItemFilter
from src.services.curation.image_facts import crop_thumbnail_url
from src.services.curation.registry_access import current_registry


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.classes.registry import RegistryDoc


PROPOSAL_TAB = 'new_class_proposals'
GENERIC_TERMS_ENV = 'OP_NEW_CLASS_GENERIC_TERMS'
NON_OBJECT_TERMS_ENV = 'OP_NEW_CLASS_NON_OBJECT_TERMS'

FLAG_EXISTING_CLASS = 'existing_class'
FLAG_GENERIC_PARENT = 'generic_parent'
FLAG_NON_OBJECT = 'non_object'


def normalize_term(term: str) -> str:
    """Lowercase, trimmed, spaces and hyphens folded to ``_``."""
    return '_'.join(term.strip().lower().replace('-', ' ').replace('_', ' ').split())


def _terms(raw: str) -> frozenset[str]:
    return frozenset(t for t in (normalize_term(p) for p in raw.split(',')) if t)


@dataclass(frozen=True)
class ProposalTermRules:
    generic_terms: frozenset[str]
    non_object_terms: frozenset[str]
    # Normalized registry group names and their '-'-separated parts.
    registry_groups: frozenset[str]
    # Normalized active class name -> class_id.
    existing_classes: dict[str, int]

    def to_wire(self) -> dict[str, Any]:
        return {
            'generic_terms': sorted(self.generic_terms),
            'non_object_terms': sorted(self.non_object_terms),
            'registry_groups_are_generic': True,
            'existing_classes_flagged': True,
            'generic_terms_env': GENERIC_TERMS_ENV,
            'non_object_terms_env': NON_OBJECT_TERMS_ENV,
        }


def load_term_rules(registry: RegistryDoc) -> ProposalTermRules:
    """Rules from the env (read per call) and the live class registry."""
    groups: set[str] = set()
    existing: dict[str, int] = {}
    for entry in registry.classes:
        group = str(getattr(entry, 'group', '') or '')
        if group:
            groups.add(normalize_term(group))
            groups.update(normalize_term(part) for part in group.split('-') if part.strip())
        if not getattr(entry, 'deprecated', False):
            existing[normalize_term(entry.class_name)] = int(entry.class_id)
    return ProposalTermRules(
        generic_terms=_terms(env_str('OP_NEW_CLASS_GENERIC_TERMS', '')),
        non_object_terms=_terms(env_str('OP_NEW_CLASS_NON_OBJECT_TERMS', '')),
        registry_groups=frozenset(g for g in groups if g),
        existing_classes=existing,
    )


def _matches_non_object_pattern(term: str, patterns: frozenset[str]) -> bool:
    """True when ``term`` (or one of its ``_``-separated tokens) matches a
    configured non-object rule.

    A plain rule (e.g. ``blur``) matches the whole term or one whole
    token, exactly as before. A rule ending in ``*`` (``unidentifiable_*``)
    also matches a term/token it PREFIXES; a rule starting with ``*``
    (``*_scene``) also matches a term/token it SUFFIXES -- so a single
    configured rule covers a family of terms (``unidentifiable_object``,
    ``dark_scene``, ``blurred_object``) instead of needing every literal
    variant enumerated.
    """
    candidates = (term, *term.split('_'))
    for pattern in patterns:
        is_prefix_rule = pattern.endswith('*') and not pattern.startswith('*')
        is_suffix_rule = pattern.startswith('*') and not pattern.endswith('*')
        if is_prefix_rule:
            stem = pattern[:-1].rstrip('_')
            if stem and any(c.startswith(stem) for c in candidates):
                return True
        elif is_suffix_rule:
            stem = pattern[1:].lstrip('_')
            if stem and any(c.endswith(stem) for c in candidates):
                return True
        elif pattern in candidates:
            return True
    return False


def classify_term(label: str, rules: ProposalTermRules) -> tuple[str | None, int | None]:
    """``(flag, class_id)``: ``flag`` is ``None`` for a term worth offering
    as a new class; ``class_id`` is set only for ``existing_class``."""
    term = normalize_term(label)
    if term in rules.existing_classes:
        return FLAG_EXISTING_CLASS, rules.existing_classes[term]
    if term in rules.generic_terms or term in rules.registry_groups:
        return FLAG_GENERIC_PARENT, None
    if _matches_non_object_pattern(term, rules.non_object_terms):
        return FLAG_NON_OBJECT, None
    return None, None


async def proposal_summary(
    session: AsyncSession, project_id: uuid.UUID, *, size: int, samples: int
) -> dict[str, Any]:
    """The proposed names over the new-class queue, each classified by the term rules: the wire body
    of ``GET /review/new_class_proposals/summary`` (``total_pending``, ``without_term``,
    ``top_terms``, ``flagged_terms``, ``term_rules``). The total is the tab's summary count; three statements in one transaction."""
    rules = load_term_rules(await current_registry())
    f = ItemFilter(review_tab=PROPOSAL_TAB)
    async with project_tx(session, project_id):
        scope = await resolve_scope(session, project_id, f)
        where = item_filter_sql(
            f, scope, extra=visibility_clauses(include_test=False, include_excluded=False)
        )
        total = (await tab_totals(session, project_id, [PROPOSAL_TAB], include_test=False))[
            PROPOSAL_TAB
        ]
        named = await raw_labels.proposal_named_count(session, project_id, where)
        groups = await raw_labels.proposal_groups(
            session, project_id, where, size=size, samples=samples
        )
        pictures = await photo_reads.crop_pictures(
            session, project_id, [c for g in groups for c in g.sample_crop_ids]
        )
    prefix = project_api_base()
    top_terms: list[dict[str, Any]] = []
    flagged_terms: list[dict[str, Any]] = []
    for group in groups:
        flag, class_id = classify_term(group.label, rules)
        entry = {
            'label': group.label,
            'count': group.n,
            'sample_crop_ids': group.sample_crop_ids,
            'sample_thumbnail_urls': [
                crop_thumbnail_url(prefix, c, pictures[c].cache_key, pictures[c].revision)
                if c in pictures
                else None
                for c in group.sample_crop_ids
            ],
            'flag': flag,
            'class_id': class_id,
        }
        (flagged_terms if flag else top_terms).append(entry)
    return {
        'total_pending': total,
        'without_term': total - named,
        'top_terms': top_terms,
        'flagged_terms': flagged_terms,
        'term_rules': rules.to_wire(),
    }


__all__ = [
    'FLAG_EXISTING_CLASS',
    'FLAG_GENERIC_PARENT',
    'FLAG_NON_OBJECT',
    'GENERIC_TERMS_ENV',
    'NON_OBJECT_TERMS_ENV',
    'ProposalTermRules',
    'classify_term',
    'load_term_rules',
    'normalize_term',
    'proposal_summary',
]
