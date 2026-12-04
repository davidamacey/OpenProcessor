"""Event groups planted for the event meanings the held-out sentences name (_eval_understand_events)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from scripts.bench import _eval_understand_data as data, _eval_understand_events as ue
from scripts.research.event_meanings import score_groups, vectors


if TYPE_CHECKING:
    from pathlib import Path

FIT = 'CC BY 4.0'
SHARE_ALIKE = 'CC BY-SA 4.0'
MEANINGS = {
    'meanings': [
        {'name': 'hiking', 'kind': 'event_kind'},
        {'name': 'camping', 'kind': 'event_kind'},
        {'name': 'picnic', 'kind': 'event_kind'},
        {'name': 'slide', 'kind': 'utility'},
        {'name': 'indoor', 'kind': 'setting'},
    ]
}
EMPTY_VOCABULARY: dict[str, Any] = {'people': [], 'places': [], 'albums': [], 'keywords': []}


def sets_of(*chip_lists: list[dict[str, Any]]) -> data.Sets:
    rows = [
        {'id': f'H{i}', 'text': f'sentence {i}', 'chips': chips, 'words': []}
        for i, chips in enumerate(chip_lists)
    ]
    return data.Sets(EMPTY_VOCABULARY, rows, [], [])


def meaning(name: str) -> dict[str, Any]:
    return {'kind': 'meaning', 'value': name}


def pin_of(kinds: dict[str, list[str]], uploaders: int = 14) -> dict[str, Any]:
    """Per kind, one group for each of ``uploaders`` uploaders; ``kinds`` maps a kind to the licence of each
    of its files (every group of the kind has one file per licence)."""
    out: dict[str, Any] = {}
    for kind, licences in kinds.items():
        groups = []
        for u in range(uploaders):
            files = [
                {'file': f'{kind}_{u:02d}_{i}.jpg', 'licence': licence}
                for i, licence in enumerate(licences)
            ]
            groups.append({'uploader': f'u{u:02d}', 'day': f'2015-06-{u + 1:02d}', 'files': files})
        out[kind] = {'groups': groups}
    return {'kinds': out}


def held_ids(pin: dict[str, Any]) -> set[str]:
    return set(score_groups.split_by_uploader(vectors.groups_from_pin(pin))[1])


def disk(root: Path, pin: dict[str, Any]) -> None:
    root.mkdir(exist_ok=True)
    for name in ue.licences_of(pin):
        (root / name).write_bytes(name.encode())


def plant(
    tmp_path: Path, pin: dict[str, Any], kinds: set[str]
) -> tuple[dict[str, Any], ue.Choice, list[tuple[str, str]]]:
    root, work = tmp_path / 'root', tmp_path / 'work'
    disk(root, pin)
    work.mkdir(exist_ok=True)
    manifest: dict[str, Any] = {'photos': []}
    tagged: list[tuple[str, str]] = []
    choice = ue.plant_event_groups(
        manifest,
        work,
        root,
        pin,
        kinds,
        45,
        lambda path, tags: tagged.append((path.name, tags['EXIF:DateTimeOriginal'])),
        lambda series, slot: f'{series}:{slot}',
    )
    return manifest, choice, tagged


def test_the_kinds_are_the_event_meanings_the_sentence_chips_name() -> None:
    sets = sets_of(
        [meaning('hiking'), {'kind': 'date', 'value': '2026-07-13..2026-07-13'}],
        [meaning('slide'), meaning('indoor')],
        [
            {
                'kind': 'rule',
                'value': {'match': 'any', 'parts': [['meaning', 'camping'], ['class', 'dog']]},
            }
        ],
    )
    assert ue.sentence_event_kinds(sets, MEANINGS) == {'hiking', 'camping'}


def test_the_real_sentences_name_hiking_and_the_pin_holds_it() -> None:
    sets = data.load_sets()
    meanings = json.loads(vectors.DEFAULT_MEANINGS.read_text())
    named = ue.sentence_event_kinds(sets, meanings)
    assert {'hiking', 'party', 'picnic'} <= named
    assert {'hiking', 'party', 'picnic'} <= set(
        json.loads(vectors.DEFAULT_PIN.read_text())['kinds']
    )


def test_only_held_half_groups_on_the_fit_licence_pool_are_chosen() -> None:
    pin = pin_of({'hiking': [FIT, FIT], 'picnic': [FIT, SHARE_ALIKE]})
    groups = vectors.groups_from_pin(pin)
    held = held_ids(pin)
    assert held
    assert held != {g.id for g in groups}
    choice = ue.choose_groups(
        {'hiking', 'picnic'}, groups, held, ue.licences_of(pin), set(ue.licences_of(pin))
    )
    assert {g.kind for g in choice.groups} == {'hiking'}
    assert len(choice.groups) == ue.GROUPS_PER_KIND
    assert all(g.id in held for g in choice.groups)
    assert choice.unservable == ('picnic',)  # every picnic group has a share-alike file


def test_a_group_with_a_file_missing_on_disk_is_not_chosen() -> None:
    pin = pin_of({'hiking': [FIT, FIT]})
    groups = vectors.groups_from_pin(pin)
    held = held_ids(pin)
    on_disk = set(ue.licences_of(pin))
    first = next(g for g in groups if g.id in held)
    choice = ue.choose_groups(
        {'hiking'}, groups, held, ue.licences_of(pin), on_disk - {first.files[1]}
    )
    assert first.id not in {g.id for g in choice.groups}
    assert len(choice.groups) == ue.GROUPS_PER_KIND


def test_the_choice_is_the_same_on_every_run_and_for_any_input_order() -> None:
    pin = pin_of({'hiking': [FIT, FIT], 'picnic': [FIT]})
    groups = vectors.groups_from_pin(pin)
    args = (held_ids(pin), ue.licences_of(pin), set(ue.licences_of(pin)))
    first = ue.choose_groups({'hiking', 'picnic'}, groups, *args)
    assert ue.choose_groups({'picnic', 'hiking'}, list(reversed(groups)), *args) == first


def test_planting_copies_whole_groups_writes_one_series_each_and_records_them(
    tmp_path: Path,
) -> None:
    pin = pin_of({'hiking': [FIT, 'CC0 1.0', 'Public domain']})
    manifest, choice, tagged = plant(tmp_path, pin, {'hiking'})
    assert len(choice.groups) == 2
    photos = manifest['photos']
    assert len(photos) == 6
    assert {p['kind'] for p in photos} == {ue.KIND}
    assert all((tmp_path / 'work' / p['file']).is_file() for p in photos)
    series = {p['group']: p['series'] for p in photos}
    assert sorted(series.values()) == [45 + ue.SERIES_OFFSET, 46 + ue.SERIES_OFFSET]
    assert [t for _, t in tagged[:3]] == [f'{series[choice.groups[0].id]}:{s}' for s in range(3)]
    record = manifest['event_groups']
    assert [(r['kind'], r['files'], r['licences']) for r in record] == [
        ('hiking', 3, ['CC BY 4.0', 'CC0 1.0', 'Public domain'])
    ] * 2
    assert {r['group'] for r in record} == {g.id for g in choice.groups}
    assert all(r['day'].startswith('2015-06-') for r in record)
    assert manifest['event_groups_unservable'] == []
    assert {r['group'] for r in record} <= held_ids(pin)


def test_a_kind_with_no_usable_group_is_named_and_the_others_are_planted(tmp_path: Path) -> None:
    pin = pin_of({'hiking': [FIT, FIT], 'camping': [SHARE_ALIKE]})
    manifest, _, _ = plant(tmp_path, pin, {'hiking', 'camping', 'cycling'})
    assert manifest['event_groups_unservable'] == ['camping', 'cycling']
    assert {r['kind'] for r in manifest['event_groups']} == {'hiking'}


def test_prepare_says_which_event_meanings_have_no_group(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    from argparse import Namespace

    from scripts.bench import library_eval_understand as lu

    monkeypatch.setattr(ue, 'plant_for_sentences', lambda *_: ue.Choice((), ('cycling',)))
    args = Namespace(events_root=tmp_path, work=tmp_path)
    assert lu.plant_sentence_events(args, {}, sets_of(), 45, lambda *_: None, lambda *_: '') == [
        'cycling'
    ]
    assert "'cycling'" in capsys.readouterr().err
    none = Namespace(events_root=None)
    assert lu.plant_sentence_events(none, {}, sets_of(), 45, lambda *_: None, lambda *_: '') == []
