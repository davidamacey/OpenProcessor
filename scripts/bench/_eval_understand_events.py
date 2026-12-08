"""Event groups for the event meanings the held-out sentences name (chapter 10, the ``sentences`` row).

A sentence such as "hiking trips" is served only when the library lists the event meaning ``hiking``, and the
product lists an event meaning when a photo group reaches its group rule (``mode: group``, ``min_share``,
``examples/meanings/default.json``). The planted public sets reach it only by chance, so ``--prepare`` plants real
groups of the pinned Commons event set (``scripts/datasets/manifests/commons_events.json``, read through RQ7's own
loaders): for each event meaning a held-out sentence names, ``GROUPS_PER_KIND`` whole groups of that kind.

The groups come from the held half of RQ7's split by uploader (``score_groups.split_by_uploader``: RQ7 fitted its
thresholds on the other half) and only when every file of the group is on the fit-licence pool (CC0, public domain,
CC BY). The pin keeps a day per file and the downloaded thumbnails carry no EXIF, so each group is written as one
series of the library (``taken``: the photos minutes apart, series days apart) and the product builds one event
from it; the group's own day goes into the record.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import _eval_understand_data as data
from scripts.research.event_meanings import score_groups, vectors


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
    from pathlib import Path

    from scripts.bench._eval_understand_data import Sets

EVENT_KIND: Final = 'event_kind'
KIND: Final = 'event_group'  # the manifest kind of a planted photo
FOLDER: Final = 'event_groups'
GROUPS_PER_KIND: Final = 2
"""A group is one event of one day; two per kind let the product's group rule fire on more than one event."""
SERIES_OFFSET: Final = 200
"""The planted groups take the series after ``first + SERIES_OFFSET``, clear of the names (``first`` on) and
the placed photos (``first + 100``)."""
FIT_LICENCE: Final = re.compile(r'^(CC0|Public domain|PD\b|CC BY(?!-SA)(\s|$))', re.IGNORECASE)


@dataclass(frozen=True)
class Choice:
    """The groups chosen for the named kinds, and the kinds with no usable group."""

    groups: tuple[vectors.Group, ...]
    unservable: tuple[str, ...]


def event_kind_names(meanings: Mapping[str, Any]) -> set[str]:
    """The names of the event meanings of a meanings document (``examples/meanings/default.json``)."""
    return {m['name'] for m in meanings['meanings'] if m.get('kind') == EVENT_KIND}


def licences_of(pin: Mapping[str, Any]) -> dict[str, str]:
    """The licence of each pinned file, by its local name."""
    return {
        f['file']: f['licence']
        for body in pin['kinds'].values()
        for g in body['groups']
        for f in g['files']
        if 'file' in f
    }


def usable(
    group: vectors.Group,
    held: Collection[str],
    licences: Mapping[str, str],
    present: Collection[str],
) -> bool:
    """A group of the held half, on disk whole, with every licence on the fit pool."""
    return (
        group.id in held
        and bool(group.files)
        and all(f in present and FIT_LICENCE.match(licences.get(f, '')) for f in group.files)
    )


def choose_groups(
    kinds: Iterable[str],
    groups: Sequence[vectors.Group],
    held: Collection[str],
    licences: Mapping[str, str],
    present: Collection[str],
    per_kind: int = GROUPS_PER_KIND,
) -> Choice:
    """``per_kind`` usable groups of each kind, by group id (opaque hashes: a fixed, unbiased order), kinds sorted.
    A kind with no usable group is named in ``unservable`` and planting goes on."""
    chosen: list[vectors.Group] = []
    missing: list[str] = []
    for kind in sorted(set(kinds)):
        pool = sorted(
            (g for g in groups if g.kind == kind and usable(g, held, licences, present)),
            key=lambda g: g.id,
        )
        chosen += pool[:per_kind]
        if not pool:
            missing.append(kind)
    return Choice(tuple(chosen), tuple(missing))


def plant_event_groups(
    manifest: dict[str, Any],
    work: Path,
    root: Path,
    pin: Mapping[str, Any],
    kinds: Iterable[str],
    first_series: int,
    write_tags: Callable[[Path, Mapping[str, Any]], None],
    taken: Callable[[int, int], str],
) -> Choice:
    """Copy the chosen groups into ``<work>/event_groups``, give each its capture times, list the photos in the
    manifest as kind ``event_group`` and the groups under ``event_groups`` (kind, group, files, licences, day,
    series; the kinds with no group under ``event_groups_unservable``). ``root`` holds the pinned files."""
    groups = vectors.groups_from_pin(pin)
    _, held = score_groups.split_by_uploader(groups)
    present = {n for n in vectors.photo_names(groups) if (root / n).is_file()}
    licences = licences_of(pin)
    choice = choose_groups(kinds, groups, set(held), licences, present)
    folder = work / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    record: list[dict[str, Any]] = []
    for k, group in enumerate(choice.groups):
        series = first_series + SERIES_OFFSET + k
        for slot, name in enumerate(group.files):
            file = f'{FOLDER}/{group.kind}_{k:02d}_{slot:02d}{name[name.rfind(".") :]}'
            shutil.copyfile(root / name, work / file)
            write_tags(work / file, {'EXIF:DateTimeOriginal': taken(series, slot)})
            manifest['photos'].append(
                {
                    'file': file,
                    'kind': KIND,
                    'identity': None,
                    'excluded': False,
                    'main_box': None,
                    'series': series,
                    'meaning': group.kind,
                    'group': group.id,
                }
            )
        record.append(
            {
                'kind': group.kind,
                'group': group.id,
                'files': len(group.files),
                'licences': sorted({licences[f] for f in group.files}),
                'day': group.day,
                'series': series,
            }
        )
    manifest['event_groups'] = record
    manifest['event_groups_unservable'] = list(choice.unservable)
    return choice


def sentence_event_kinds(sets: Sets, meanings: Mapping[str, Any]) -> set[str]:
    """The event meanings a held-out sentence names (a ``meaning`` chip, a rule's leaves included)."""
    return data.required_entries(sets.vocabulary, sets)['meanings'] & event_kind_names(meanings)


def plant_for_sentences(
    manifest: dict[str, Any],
    work: Path,
    root: Path,
    sets: Sets,
    first_series: int,
    write_tags: Callable[[Path, Mapping[str, Any]], None],
    taken: Callable[[int, int], str],
    pin_path: Path = vectors.DEFAULT_PIN,
    meanings_path: Path = vectors.DEFAULT_MEANINGS,
) -> Choice:
    """``plant_event_groups`` for the event meanings the sentences of ``sets`` name, from the pinned set."""
    kinds = sentence_event_kinds(sets, json.loads(meanings_path.read_text(encoding='utf-8')))
    pin = json.loads(pin_path.read_text(encoding='utf-8'))
    return plant_event_groups(manifest, work, root, pin, kinds, first_series, write_tags, taken)
