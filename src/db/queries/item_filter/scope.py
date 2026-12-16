"""What the filter translator needs from the request, resolved once before it runs.

A class name becomes the ids of its family (the class and every class merged into it) by the
registry read in :func:`src.db.repos.item_reads.resolve_scope`; the translator only binds them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    import uuid

    from src.domain.region_text import BoxTextQuery


@dataclass(frozen=True)
class FilterScope:
    """Class families of one filter. An empty tuple matches no class.

    A name the registry knows names its class family; a name it does not know is a detector
    proposal (``proposal_names``), matched on items that have no class."""

    class_family: tuple[int, ...] = ()
    proposal_names: tuple[str, ...] = ()
    exclude_family: tuple[int, ...] = ()
    class_id_family: tuple[int, ...] = ()
    location_policy: str | None = None
    """The bound project's ``location_policy`` (one of ``LOCATION_POLICIES``), read when the filter
    has a location field; ``None`` when no field needs it."""
    project_id: uuid.UUID | None = None
    """The bound project, for a field whose lookup is not a per-row match on the outer row (the
    near-duplicate group): it names the project beside row-level security. Set by
    :func:`~src.db.repos.item_reads.resolve_scope`."""
    item_vector_table: str | None = None
    item_space_id: uuid.UUID | None = None
    """The project's primary item space (its vector table and id), read when the filter sets
    ``embedding_state``."""
    faces_served: bool = False
    """Whether the bound project's faces may answer a face filter: a workspace under a deployment that allows faces,
    set by :func:`~src.db.repos.item_reads.resolve_scope` when the filter names a face field; a library reads its faces
    through its own people routes, so this filter refuses them (fail closed)."""
    box_text: BoxTextQuery | None = None
    box_text_keys: tuple[int, ...] | None = None
    """The filter's ``region_text`` resolved by :func:`src.services.curation.region_text_search.
    resolve_box_text`: the match form, and for a fragment the item keys the fragment copy named
    (``None``: the copy named more than the list cap, so the per-item test is the predicate)."""
    box_text_video_keys: tuple[str, ...] = ()
    """The look-alike keys a library's plate search matched in the readings of videos (``text_key``); the plate
    filter reads the videos that hold one beside the photos."""
    item_words: tuple[str, ...] | None = None
    item_words_keys: tuple[int, ...] | None = None
    """The filter's ``item_text`` resolved by :func:`src.db.repos.item_reads.resolve_scope`: its
    words as the word copy stores them, and the item keys ``txt.word_items`` named (``None``: the
    longest word is short or the probe named more than the list cap, so the per-item test is the
    predicate)."""
    detector_family: tuple[int, ...] = ()
    """The analyser ids of the detectors a ``detectors`` filter names (every configuration of each
    name and version); empty matches no item, as an empty class family does."""
    excluded_detector_ids: tuple[int, ...] | None = None
    """The analyser ids of the detectors switched off for training, read when the filter sets
    ``in_training_set``; ``None`` means not resolved (the form refuses, never "every detector in")."""


@dataclass
class Binder:
    """Names the bound values of one statement; the page statement adds its own beside them."""

    params: dict[str, Any] = field(default_factory=dict)
    prefix: str = 'flt'
    """A statement that holds two binders (the filter's and its own) gives its own another prefix."""

    def bind(self, value: Any, *, cast: str | None = None) -> str:
        name = f'{self.prefix}{len(self.params)}'
        self.params[name] = value
        return f'CAST(:{name} AS {cast})' if cast else f':{name}'


def bind_project(project: uuid.UUID | None, b: Binder, *, field: str) -> str:
    """The bound project of the statement as a bound value; a ``field`` filter with no project refuses
    (fail closed). A lookup that names the project beside row-level security reads the index that
    leads with ``project_id`` and does not rely on the row policy and a global key alone."""
    if project is None:
        msg = f'a {field} filter needs the bound project (resolve_scope sets it)'
        raise ValueError(msg)
    return b.bind(project, cast='uuid')


def name_spellings(names: list[str]) -> list[str]:
    """The lower-case spellings a detector's own label can have for each class name: the slug,
    the spaced form and the hyphenated form."""
    out: set[str] = set()
    for name in names:
        slug = normalize_class_name(name)
        if slug:
            out.update((slug, slug.replace('_', ' '), slug.replace('_', '-')))
    return sorted(out)
