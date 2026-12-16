"""The import of the region profile and the prompt packs (plan 25 card E9a): the 0.7.0 environment values become
config-store documents of every project that has none.

What a 0.7.0 install ran from its environment was one deployment-wide region profile (``OP_REGION_PROFILE_PATH``
and ``OP_REGION_DETECTION_<FIELD>`` over it, ``OP_ITEM_TEXT_*`` for the item text) and the prompt pack files
(``OP_PROMPT_PACK_PATH``, ``OP_PROMPT_PACK_PATHS``). The profile becomes the document ``deployment-default`` and is
activated in each project that never activated a region profile; each pack file becomes a pack document, and the
``OP_PROMPT_PACK_PATH`` pack is activated in each project that never activated a pack. A value or file that cannot
be read stops the import with the variable named and nothing is written. A project that already has the document, or
an activation, keeps it: the import never overwrites. Names only are ever returned, never a value.

The files are read where the import runs (the ``db-migrate`` container), which has the image's ``/app/examples``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config.detection_profile import DetectionProfile
from src.config.env import EnvError, parse_bool, parse_float
from src.db.engine import run_with_engine
from src.db.repos import config as config_repo, config_activations
from src.db.session import async_session_factory, project_tx
from src.services.config_store.pack_validation import NAME_RE, RESERVED_NAMES
from src.services.config_store.profiles import profile_body
from src.services.detection.profile_registry import region_profile_from_file
from src.services.labeling.vlm_prompts import BUILT_IN_PACKS, PromptPack


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping


REGION_PREFIX = 'OP_REGION_DETECTION_'
PROFILE_SELECT = 'OP_REGION_PROFILE'
PROFILE_PATH = 'OP_REGION_PROFILE_PATH'
ITEM_TEXT_ENABLED = 'OP_ITEM_TEXT_ENABLED'
ITEM_TEXT_MIN_CONFIDENCE = 'OP_ITEM_TEXT_MIN_CONFIDENCE'
PACK_PATH = 'OP_PROMPT_PACK_PATH'
PACK_PATHS = 'OP_PROMPT_PACK_PATHS'
DOCUMENT_NAME = 'deployment-default'
IMPORTED_BY = 'settings_import'
PROFILE_AXIS = 'detection_profile'
PACK_AXIS = 'prompt_pack'
Problems = list[tuple[tuple[str, ...], str]]


class DocumentsRefusedError(Exception):
    """Nothing was written: ``problems`` is ``(variable names, why)`` for each refusal."""

    def __init__(self, problems: Problems) -> None:
        self.problems = problems
        super().__init__('; '.join(f'{", ".join(n)}: {why}' for n, why in problems))


@dataclass(frozen=True)
class PackDocument:
    name: str
    body: dict[str, Any]
    default: bool
    """The ``OP_PROMPT_PACK_PATH`` pack: activated where no pack is."""


@dataclass(frozen=True)
class Documents:
    profile: dict[str, Any] | None = None
    """The body of the region profile document, or ``None`` when the values name no profile."""
    packs: list[PackDocument] = field(default_factory=list)
    profile_names: tuple[str, ...] = ()
    pack_names: tuple[str, ...] = ()
    unused: tuple[str, ...] = ()
    """Names with a value that no profile came out of (item text with no profile to hold it)."""
    unknown: tuple[str, ...] = ()
    """``OP_REGION_DETECTION_`` names that are no field of a profile (0.7.0 ignored them too)."""


def is_profile_name(name: str) -> bool:
    return name.startswith(REGION_PREFIX) or name in {
        PROFILE_SELECT,
        PROFILE_PATH,
        ITEM_TEXT_ENABLED,
        ITEM_TEXT_MIN_CONFIDENCE,
    }


def _set(values: Mapping[str, str], names: list[str]) -> list[str]:
    return sorted(n for n in names if values.get(n, '').strip())


def _profile(values: Mapping[str, str], problems: Problems) -> dict[str, Any] | None:
    """The profile body the values name; the problems get every refusal."""
    path = values.get(PROFILE_PATH, '').strip()
    base: DetectionProfile | None = None
    if path:
        try:
            base = region_profile_from_file(path, source=PROFILE_PATH)
        except (OSError, ValueError, TypeError) as exc:
            reason = (
                str(exc) if isinstance(exc, ValueError) and 'region profile' in str(exc) else ''
            )
            problems.append(
                ((PROFILE_PATH,), reason or 'the file cannot be read as a region profile')
            )
            return None
    elif values.get(PROFILE_SELECT, '').strip():
        problems.append(
            (
                (PROFILE_SELECT,),
                (
                    'it names a profile that only startup code registers; create the profile on the Region profiles screen'
                ),
            )
        )
        return None
    try:
        profile = DetectionProfile.from_values(values, REGION_PREFIX, name=DOCUMENT_NAME, base=base)
        if values.get(ITEM_TEXT_ENABLED, '').strip():
            profile = replace(
                profile,
                item_text_enabled=parse_bool(ITEM_TEXT_ENABLED, values[ITEM_TEXT_ENABLED].strip()),
            )
        if values.get(ITEM_TEXT_MIN_CONFIDENCE, '').strip():
            profile = replace(
                profile,
                item_text_min_confidence=parse_float(
                    ITEM_TEXT_MIN_CONFIDENCE,
                    values[ITEM_TEXT_MIN_CONFIDENCE].strip(),
                    minimum=0.0,
                    maximum=1.0,
                ),
            )
    except EnvError as exc:
        problems.append(((exc.name,), exc.why))
        return None
    return profile_body(replace(profile, name=DOCUMENT_NAME))


def _packs(values: Mapping[str, str], problems: Problems) -> list[PackDocument]:
    """The pack files named, in order: the default pack first, each file once."""
    named = [(PACK_PATH, values.get(PACK_PATH, '').strip())] + [
        (PACK_PATHS, part.strip()) for part in values.get(PACK_PATHS, '').split(',')
    ]
    packs: dict[str, PackDocument] = {}
    built_in = {p.name for p in BUILT_IN_PACKS}
    for variable, path in named:
        if not path:
            continue
        try:
            pack = PromptPack.from_json(Path(path))
        except (OSError, TypeError, ValueError):
            problems.append(((variable,), 'a pack file cannot be read as a prompt pack'))
            continue
        if not NAME_RE.match(pack.name) or pack.name in RESERVED_NAMES or pack.name in built_in:
            problems.append(
                ((variable,), 'a pack file has a name a document cannot take (rename the pack)')
            )
            continue
        if pack.name not in packs:
            body = pack.to_dict()
            body.pop('name', None)
            packs[pack.name] = PackDocument(pack.name, body, default=variable == PACK_PATH)
    return list(packs.values())


def documents_of(values: Mapping[str, str]) -> Documents:
    """What the values ask for. :class:`DocumentsRefusedError` naming each variable the reader or a file refuses."""
    fields_upper = {f.name.upper() for f in fields(DetectionProfile)}
    unknown = tuple(
        sorted(
            n
            for n in _set(values, list(values))
            if n.startswith(REGION_PREFIX) and n[len(REGION_PREFIX) :] not in fields_upper
        )
    )
    profile_names = [
        n for n in _set(values, [n for n in values if is_profile_name(n)]) if n not in unknown
    ]
    pack_names = _set(values, [PACK_PATH, PACK_PATHS])
    problems: Problems = []
    profile = None
    unused: tuple[str, ...] = ()
    has_profile = any(n not in {ITEM_TEXT_ENABLED, ITEM_TEXT_MIN_CONFIDENCE} for n in profile_names)
    if has_profile:
        profile = _profile(values, problems)
    else:
        unused = tuple(profile_names)
    packs = _packs(values, problems) if pack_names else []
    if problems:
        raise DocumentsRefusedError(problems)
    return Documents(profile, packs, tuple(profile_names), tuple(pack_names), unused, unknown)


async def _write_project(project: uuid.UUID, documents: Documents) -> bool:
    wrote = False
    async with async_session_factory()() as session, project_tx(session, project):
        if documents.profile is not None and (
            await config_activations.get_activation(session, project, PROFILE_AXIS) is None
        ):
            doc = await config_repo.get_config(
                session, project_id=project, kind='region_profile', name=DOCUMENT_NAME
            ) or await config_repo.save_config(
                session, project_id=project, kind='region_profile', name=DOCUMENT_NAME,
                body=documents.profile, expected_revision=None, by=IMPORTED_BY,
            )  # fmt: skip
            await config_repo.activate(
                session, project_id=project, axis=PROFILE_AXIS, config_id=doc.id,
                revision=doc.revision, expected_active=None, by=IMPORTED_BY,
            )  # fmt: skip
            wrote = True
        for pack in documents.packs:
            stored = await config_repo.get_config(
                session, project_id=project, kind='prompt_pack', name=pack.name
            )
            if stored is None:
                stored = await config_repo.save_config(
                    session, project_id=project, kind='prompt_pack', name=pack.name,
                    body=pack.body, expected_revision=None, by=IMPORTED_BY,
                )  # fmt: skip
                wrote = True
            if (
                pack.default
                and await config_activations.get_activation(session, project, PACK_AXIS) is None
            ):
                await config_repo.activate(
                    session, project_id=project, axis=PACK_AXIS, config_id=stored.id,
                    revision=stored.revision, expected_active=None, by=IMPORTED_BY,
                )  # fmt: skip
                wrote = True
    return wrote


async def _write_all(projects: list[uuid.UUID], documents: Documents) -> bool:
    wrote = False
    for project in projects:
        wrote |= await _write_project(project, documents)
    return wrote


def write_to_projects(projects: list[uuid.UUID], documents: Documents) -> bool:
    """Create the documents in each project that lacks them, in a transaction of its own; ``True`` when at least
    one project took something. Runs its own event loop and engine: the import is a one-shot process."""
    return asyncio.run(
        run_with_engine(_write_all(projects, documents), 'op-settings-import', one_shot=True)
    )
