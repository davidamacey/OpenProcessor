"""The values of the 0.7.0 region profile, item text and prompt packs, read into the documents the upgrade writes
(plan 25 card E9a). Which project takes what is decided in :mod:`project_documents`.

What a 0.7.0 install ran from its environment was one deployment-wide region profile (``OP_REGION_PROFILE_PATH``
and ``OP_REGION_DETECTION_<FIELD>`` over it), the item text settings (``OP_ITEM_TEXT_*``, applied by the worker to
whatever profile a project ran) and the prompt pack files (``OP_PROMPT_PACK_PATH``, ``OP_PROMPT_PACK_PATHS``).
Here those become a profile body named as 0.7.0 stamped its results (the file's name, ``OP_REGION_DETECTION_NAME``
or ``region``, so the region results of 0.7.0 stay current), the item text values that were set, and one document
per pack file. A value or file that cannot be read stops the import with the variable named. Names only are ever
returned, never a value.

The files are read where the import runs (the ``db-migrate`` container), which has the image's ``/app/examples``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config.detection_profile import DetectionProfile
from src.config.env import EnvError, parse_bool, parse_float
from src.services.config_store.pack_validation import NAME_RE, RESERVED_NAMES
from src.services.config_store.profile_field_checks import PROFILE_FIELD_RANGES
from src.services.config_store.profiles import profile_body
from src.services.detection.profile_registry import region_profile_from_file
from src.services.labeling.vlm_prompts import BUILT_IN_PACKS, PromptPack


if TYPE_CHECKING:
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
    variable: str = PACK_PATH
    """The variable that named the file, for a refusal."""


@dataclass(frozen=True)
class Documents:
    profile: dict[str, Any] | None = None
    """The body of the region profile document, or ``None`` when the values name no profile."""
    document_names: tuple[str, ...] = ()
    """The names the profile document may take, in order: the name 0.7.0 stamped its results with, then
    :data:`DOCUMENT_NAME` (when the first is no name a document can take or is taken by other contents)."""
    item_text: dict[str, Any] = field(default_factory=dict)
    """The ``item_text_*`` profile fields the values set: they reach every project's active profile."""
    packs: list[PackDocument] = field(default_factory=list)
    profile_names: tuple[str, ...] = ()
    pack_names: tuple[str, ...] = ()
    item_text_names: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    """``OP_REGION_DETECTION_`` names that are no field of a profile (0.7.0 ignored them too)."""

    @property
    def profile_name(self) -> str | None:
        """The profile's own name, the one 0.7.0 stamped; ``None`` when there is no profile."""
        return self.document_names[0] if self.profile is not None and self.document_names else None


def is_profile_name(name: str) -> bool:
    return name.startswith(REGION_PREFIX) or name in {
        PROFILE_SELECT,
        PROFILE_PATH,
        ITEM_TEXT_ENABLED,
        ITEM_TEXT_MIN_CONFIDENCE,
    }


def _set(values: Mapping[str, str], names: list[str]) -> list[str]:
    return sorted(n for n in names if values.get(n, '').strip())


def _item_text(values: Mapping[str, str]) -> dict[str, Any]:
    """The item text values that are set, as profile fields; :class:`EnvError` naming a value that cannot be read."""
    out: dict[str, Any] = {}
    if values.get(ITEM_TEXT_ENABLED, '').strip():
        out['item_text_enabled'] = parse_bool(ITEM_TEXT_ENABLED, values[ITEM_TEXT_ENABLED].strip())
    if values.get(ITEM_TEXT_MIN_CONFIDENCE, '').strip():
        out['item_text_min_confidence'] = parse_float(
            ITEM_TEXT_MIN_CONFIDENCE,
            values[ITEM_TEXT_MIN_CONFIDENCE].strip(),
            minimum=0.0,
            maximum=1.0,
        )
    return out


def _range_problems(profile: DetectionProfile, values: Mapping[str, str]) -> Problems:
    """A value a profile document refuses (the range checks of the Region profiles screen), naming the variable: an
    imported value out of range would block every later save of the document."""
    problems: Problems = []
    for name, (low, high) in PROFILE_FIELD_RANGES.items():
        value = getattr(profile, name)
        if low <= value <= high and not (name == 'region_nms_iou' and value <= 0):
            continue
        variable = f'{REGION_PREFIX}{name.upper()}'
        problems.append(
            (
                (variable if variable in values else PROFILE_PATH,),
                f'{name} must be between {low} and {high}',
            )
        )
    return problems


def _profile(
    values: Mapping[str, str], item_text: Mapping[str, Any], problems: Problems
) -> tuple[str, dict[str, Any]] | None:
    """The profile name and body the values name; the problems get every refusal."""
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
        profile = replace(
            DetectionProfile.from_values(values, REGION_PREFIX, name='region', base=base),
            **item_text,
        )
    except EnvError as exc:
        problems.append(((exc.name,), exc.why))
        return None
    range_problems = _range_problems(profile, values)
    problems.extend(range_problems)
    return None if range_problems else (profile.name, profile_body(profile))


def _document_names(profile_name: str) -> tuple[str, ...]:
    """The names the profile document may take: its own when a document can carry it, then the fixed one."""
    usable = NAME_RE.match(profile_name) and profile_name not in RESERVED_NAMES
    return (
        (profile_name, DOCUMENT_NAME)
        if usable and profile_name != DOCUMENT_NAME
        else (DOCUMENT_NAME,)
    )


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
            packs[pack.name] = PackDocument(pack.name, body, variable == PACK_PATH, variable)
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
    item_text_names = tuple(
        n for n in profile_names if n in {ITEM_TEXT_ENABLED, ITEM_TEXT_MIN_CONFIDENCE}
    )
    problems: Problems = []
    item_text: dict[str, Any] = {}
    try:
        item_text = _item_text(values)
    except EnvError as exc:
        problems.append(((exc.name,), exc.why))
    named_profile = None
    if any(n not in item_text_names for n in profile_names):
        named_profile = _profile(values, item_text, problems)
    packs = _packs(values, problems) if pack_names else []
    if problems:
        raise DocumentsRefusedError(problems)
    profile = None if named_profile is None else named_profile[1]
    names = () if named_profile is None else _document_names(named_profile[0])
    return Documents(
        profile,
        names,
        item_text,
        packs,
        tuple(profile_names),
        tuple(pack_names),
        item_text_names,
        unknown,
    )
