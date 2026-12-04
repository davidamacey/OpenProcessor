"""The test library of chapter 10's evaluation kit and the vocabulary check (lane EK10).

The library is chapter 8's memories library (``library_eval_memories``: public people with capture times, series,
utility photos; written by its own ``prepare``) plus, written here:

* ``g*.jpg``  public Commons geotagged photos copied with their own EXIF (position, camera), chosen so every camera
  of the vocabulary that the folders hold is present;
* ``p*.jpg``  face-free COCO photos with a GPS position written at a site of ``PLACE_SITES`` (one site per place
  the vocabulary names), and the vocabulary's cameras that no Commons photo carries, written into their EXIF;
* ``n*.jpg``  one short series for each person the sets name whom the memories series do not hold.

RQ1's sets (``scripts/research/sentence_parser/sets``) were written against ``vocabulary.json``. The library cannot
hold all of it (two people are not in the public Commons set, some cannot be grouped into a person), so the check is
by need: an entry that an expected parse names, or whose name is a word of a sentence or question, must be held
(``missing_required`` is a mismatch, exit 3); an entry nothing uses may be missing (listed); an entry the library
holds beyond the vocabulary whose name is a word of a text changes that text's parse (``extra_in_text``, exit 3).
Counts and ids of the snapshot (random in RQ1's builder) are never compared; names, kinds and (make, model) pairs are.
"""

from __future__ import annotations

import json
import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.bench._eval_fake_endpoint import fold


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SETS_DIR = REPO_ROOT / 'scripts' / 'research' / 'sentence_parser' / 'sets'
SOURCE = 'library_eval_understand'
GEOTAGGED_COUNT = 500
PLACED_PER_SITE = 3
NAMES_SERIES_PHOTOS = 12
ALBUM_PHOTOS = 20
KEYWORD_PHOTOS = 25
VOCABULARY_KINDS = ('people', 'places', 'cameras', 'albums', 'keywords', 'meanings')

# One site (name, latitude, longitude) for every place of the vocabulary: the 24 towns, the places the towns do not
# cover (a region or a country with no town of its own) and the capital of three countries with no town.
PLACE_SITES: tuple[tuple[str, float, float], ...] = (
    ('Berlin', 52.5200, 13.4050), ('Paris', 48.8566, 2.3522), ('London', 51.5074, -0.1278),
    ('Amsterdam', 52.3676, 4.9041), ('Vienna', 48.2082, 16.3738), ('Prague', 50.0755, 14.4378),
    ('Rome', 41.9028, 12.4964), ('Barcelona', 41.3874, 2.1686), ('Zurich', 47.3769, 8.5417),
    ('New York', 40.7128, -74.0060), ('Tokyo', 35.6762, 139.6503), ('Florence', 43.7696, 11.2558),
    ('Venice', 45.4408, 12.3155), ('Munich', 48.1351, 11.5820), ('Lisbon', 38.7223, -9.1393),
    ('Kyoto', 35.0116, 135.7681), ('Salzburg', 47.8095, 13.0550), ('Lyon', 45.7640, 4.8357),
    ('Oslo', 59.9139, 10.7522), ('Athens', 37.9838, 23.7275), ('Sydney', -33.8688, 151.2093),
    ('San Francisco', 37.7749, -122.4194), ('Reykjavik', 64.1466, -21.9426), ('Dublin', 53.3498, -6.2603),
    ('Sapporo', 43.0618, 141.3545), ('Naha', 26.2124, 127.6809), ('Faro', 37.0194, -7.9304),
    ('Bern', 46.9480, 7.4474), ('Innsbruck', 47.2692, 11.4041), ('Marseille', 43.2965, 5.3698),
    ('Ottawa', 45.4215, -75.6972), ('Brasilia', -15.7939, -47.8828), ('Bangkok', 13.7563, 100.5018),
)  # fmt: skip
# which site holds a place that is not a town: the site named is a place inside it
SITE_OF_PLACE: dict[str, str] = {
    'country:CH': 'Zurich', 'country:AT': 'Vienna', 'country:DE': 'Berlin', 'country:JP': 'Tokyo',
    'country:CZ': 'Prague', 'country:NL': 'Amsterdam', 'country:US': 'New York', 'country:GB': 'London',
    'country:FR': 'Paris', 'country:IT': 'Rome', 'country:ES': 'Barcelona', 'country:PT': 'Lisbon',
    'country:NO': 'Oslo', 'country:GR': 'Athens', 'country:IS': 'Reykjavik', 'country:AU': 'Sydney',
    'country:CA': 'Ottawa', 'country:BR': 'Brasilia', 'country:TH': 'Bangkok', 'country:IE': 'Dublin',
    'admin1:IT.16': 'Florence', 'admin1:IT.07': 'Rome', 'admin1:DE.02': 'Munich',
    'admin1:ES.56': 'Barcelona', 'admin1:GB.ENG': 'London', 'admin1:FR.11': 'Paris',
    'admin1:NL.07': 'Amsterdam', 'admin1:US.CA': 'San Francisco', 'admin1:JP.01': 'Sapporo',
    'admin1:JP.47': 'Naha', 'admin1:PT.09': 'Faro', 'admin1:CH.BE': 'Bern', 'admin1:AT.05': 'Innsbruck',
    'admin1:FR.93': 'Marseille',
}  # fmt: skip


class VocabularyError(RuntimeError):
    """The sets and the library cannot agree (a name the sets need has no place in the library)."""


@dataclass(frozen=True)
class Sets:
    """RQ1's snapshot and sets, read from one folder."""

    vocabulary: dict[str, Any]
    sentences: list[dict[str, Any]]
    questions: list[dict[str, Any]]
    tune_sentences: list[dict[str, Any]]

    @property
    def texts(self) -> list[str]:
        return [r['text'] for r in (*self.sentences, *self.questions)]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_sets(folder: Path = SETS_DIR, vocabulary: Path | None = None) -> Sets:
    """The held-out sentences and questions, the tune sentences and the vocabulary snapshot."""
    return Sets(
        vocabulary=json.loads((vocabulary or folder / 'vocabulary.json').read_text()),
        sentences=read_jsonl(folder / 'sentences_heldout.jsonl'),
        questions=read_jsonl(folder / 'questions_heldout.jsonl'),
        tune_sentences=read_jsonl(folder / 'sentences_tune.jsonl'),
    )


# ------------------------------------------------------------------ the vocabulary the library holds


@dataclass
class Held:
    """What a library holds, by kind: names (a place as ``(kind, name)``, a camera as ``(make, model)``)."""

    people: set[str] = field(default_factory=set)
    places: set[tuple[str, str]] = field(default_factory=set)
    cameras: set[tuple[str, str]] = field(default_factory=set)
    albums: set[str] = field(default_factory=set)
    keywords: set[str] = field(default_factory=set)
    meanings: set[str] = field(default_factory=set)

    def as_json(self) -> dict[str, list[Any]]:
        return {
            k: sorted(map(list, v) if k in ('places', 'cameras') else v)
            for k, v in vars(self).items()
        }


def camera_model_matches(run: str, make: str, model: str) -> bool:
    """RQ1's brief: ``run`` (folded) is a prefix of the words of ``model``, or of the model without its leading
    make word when the model starts with the make's first word."""
    words = fold(model).split()
    head = fold(make).split()[:1]
    options = [words]
    if head and words[:1] == head:
        options.append(words[1:])
    want = run.split()
    return bool(want) and any(o[: len(want)] == want for o in options)


def _contains(folded_text: str, name: str) -> bool:
    key = fold(name)
    return bool(key) and f' {key} ' in f' {folded_text} '


def _chip_needs(snapshot: Mapping[str, Any]) -> dict[str, tuple[str, Callable[[Any], list[Any]]]]:
    """For each chip kind of an expected parse: the kind of entry it needs and which entries its value names."""
    people = {p['id']: p['name'] for p in snapshot['people']}
    places = {p['key']: (p['kind'], p['name']) for p in snapshot['places']}
    albums = {a['id']: a['title'] for a in snapshot['albums']}
    return {
        'person': ('people', lambda v: [people[v]]),
        'person_any': ('people', lambda v: [people[x] for x in v]),
        'place': ('places', lambda v: [places[v]]),
        'album': ('albums', lambda v: [albums[v]]),
        'keyword': ('keywords', lambda v: [v]),
        'meaning': ('meanings', lambda v: [v]),
        'camera_make': ('camera_makes', lambda v: [v]),
        'camera_model': ('camera_runs', lambda v: [v]),
    }


def rows_not_in_library(
    snapshot: Mapping[str, Any], held: Held, rows: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, list[Any]]]:
    """The rows whose expected parse or text needs an entry the library does not hold, by row id, with the
    missing entries by kind. The product cannot serve a chip for what the library lacks (a person its grouping
    made no person for, a place the gazetteer names otherwise), so such a row cannot be scored against it."""
    out: dict[str, dict[str, list[Any]]] = {}
    for row in rows:
        missing = compare_vocabulary(snapshot, held, Sets(dict(snapshot), [dict(row)], [], []))[
            'missing_required'
        ]
        if any(missing.values()):
            out[row['id']] = {k: v for k, v in missing.items() if v}
    return out


def required_entries(snapshot: Mapping[str, Any], sets: Sets) -> dict[str, set[Any]]:
    """What the held-out sets need from the library: entries an expected parse names, and entries whose name is
    a word run of a text (a text that holds a name the library lacks would parse differently)."""
    needs = _chip_needs(snapshot)
    need: dict[str, set[Any]] = {
        k: set() for k in (*VOCABULARY_KINDS, 'camera_makes', 'camera_runs')
    }

    def chip(kind: str, value: Any) -> None:
        if kind == 'rule':
            for part_kind, part_value in value['parts']:
                chip(part_kind, part_value)
        elif kind in needs:  # a date or a class needs nothing of the library's names
            key, names = needs[kind]
            need[key].update(names(value))

    for row in sets.sentences:
        for c in row['chips']:
            chip(c['kind'], c['value'])
    folded = [fold(t) for t in sets.texts]
    named = (
        ('people', snapshot['people'], lambda p: p['name'], lambda p: p['name']),
        ('places', snapshot['places'], lambda p: p['name'], lambda p: (p['kind'], p['name'])),
        ('albums', snapshot['albums'], lambda a: a['title'], lambda a: a['title']),
        ('keywords', snapshot['keywords'], lambda k: k['name'], lambda k: k['name']),
    )
    for key, entries, name_of, entry_of in named:
        need[key].update(
            entry_of(e) for e in entries if any(_contains(t, name_of(e)) for t in folded)
        )
    return need


def _unheld(names: Iterable[str], held: Iterable[str]) -> list[str]:
    """The ``names`` the ``held`` entries do not spell (compared folded: the product keeps a file's own
    spelling of a keyword, 'Cat', where the snapshot has 'cat', and the chip compares them folded too)."""
    held_folded = {fold(h) for h in held}
    return sorted(n for n in names if fold(n) not in held_folded)


def compare_vocabulary(snapshot: Mapping[str, Any], held: Held, sets: Sets) -> dict[str, Any]:
    """The check of the snapshot against what the library holds; ``ok`` is false on any required entry missing
    or any held extra whose name is a word of a text. People, albums and keywords compare by folded name."""
    need = required_entries(snapshot, sets)
    folded = [fold(t) for t in sets.texts]
    snap_people = {p['name'] for p in snapshot['people']}
    snap_places = {(p['kind'], p['name']) for p in snapshot['places']}
    snap_cameras = {(c['make'], c['model']) for c in snapshot['cameras']}
    snap_albums = {a['title'] for a in snapshot['albums']}
    snap_keywords = {k['name'] for k in snapshot['keywords']}
    snap_meanings = {m['name'] for m in snapshot['meanings']}
    missing: dict[str, list[Any]] = {
        'people': _unheld(need['people'], held.people),
        'places': sorted(need['places'] - held.places),
        'albums': _unheld(need['albums'], held.albums),
        'keywords': _unheld(need['keywords'], held.keywords),
        'meanings': sorted(need['meanings'] - held.meanings),
        'cameras': sorted(
            [
                f'make {m}'
                for m in need['camera_makes']
                if not any(fold(mk) == fold(m) for mk, _ in held.cameras)
            ]
            + [
                f'model {r}'
                for r in need['camera_runs']
                if not any(camera_model_matches(r, mk, md) for mk, md in held.cameras)
            ]
        ),
    }
    unused = {
        'people': len(_unheld(snap_people - need['people'], held.people)),
        'places': len(snap_places - held.places - need['places']),
        'cameras': len(snap_cameras - held.cameras),
        'albums': len(_unheld(snap_albums - need['albums'], held.albums)),
        'keywords': len(_unheld(snap_keywords - need['keywords'], held.keywords)),
        'meanings': len(snap_meanings - held.meanings - need['meanings']),
    }
    extras = {
        'people': set(_unheld(held.people, snap_people)),
        'places': {n for _, n in held.places - snap_places},
        'albums': set(_unheld(held.albums, snap_albums)),
        'keywords': set(_unheld(held.keywords, snap_keywords)),
        'cameras': {md for _, md in held.cameras - snap_cameras},
    }
    in_text = {
        kind: sorted(n for n in names if any(_contains(t, n) for t in folded))
        for kind, names in extras.items()
    }
    in_text = {k: v for k, v in in_text.items() if v}
    return {
        'ok': not any(missing.values()) and not in_text,
        'missing_required': {k: v for k, v in missing.items() if v},
        'missing_unused': unused,
        'extra_in_text': in_text,
        'extra_held': {k: len(v) for k, v in extras.items() if v},
    }


# ------------------------------------------------------------------ choosing the photos


def fixture_hosts(photos: Iterable[Mapping[str, Any]]) -> set[str]:
    """The identities that can carry a fixture name: those with at least ``MIN_GATED_FACES`` photos whose main
    face the curated references mapped (``main_box``). The library names a person by the faces its references
    vote for; an identity the references refused, or map in a few photos, gets no person, and a sentence that
    names it cannot be served (w2: Sam, Mia and Leo landed on such identities)."""
    from scripts.bench.library_eval_exclusion import MIN_GATED_FACES

    boxed = Counter(p['identity'] for p in photos if p['kind'] == 'face' and p.get('main_box'))
    return {i for i, n in boxed.items() if n >= MIN_GATED_FACES}


def plan_person_names(
    eligible: Iterable[str],
    required_people: set[str],
    fixtures: Sequence[str],
    hosts: set[str],
    seed: int,
) -> dict[str, str]:
    """The name each identity is given in the library: its own, except that each fixture name (an invented first
    name the sets use) replaces the name of one of the ``hosts`` that nothing in the sets needs (seeded choice).

    Raises ``VocabularyError`` when too few hosts are spare for the fixtures.
    """
    identities = sorted(eligible)
    spare = [i for i in identities if i not in required_people and i in hosts]
    random.Random(seed).shuffle(spare)
    if len(spare) < len(fixtures):
        raise VocabularyError(
            f'{len(fixtures)} fixture names need {len(fixtures)} spare identities with faces the references '
            f'map; {len(spare)} are spare'
        )
    renamed = dict(zip(spare, fixtures, strict=False))
    return {i: renamed.get(i, i) for i in identities}


def sites_missing_for(snapshot: Mapping[str, Any]) -> list[str]:
    """The places of the snapshot that have no site to put a photo at (a town not in ``PLACE_SITES`` and a
    region or country not in ``SITE_OF_PLACE``)."""
    sites = {s[0] for s in PLACE_SITES}
    out = []
    for p in snapshot['places']:
        site = p['name'] if p['kind'] == 'locality' else SITE_OF_PLACE.get(p['key'])
        if site not in sites:
            out.append(p['key'])
    return out


def select_geotagged(
    rows: Sequence[Mapping[str, Any]], wanted: Iterable[tuple[str, str]], count: int, seed: int
) -> list[dict[str, Any]]:
    """Up to ``count`` rows (``file``, ``make``, ``model``): first one photo of every wanted (make, model) pair
    the rows hold, then the rest in a seeded order. Deterministic for the same rows and seed."""
    ordered = sorted(rows, key=lambda r: str(r['file']))
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pair in sorted(set(wanted)):
        hit = next(
            (r for r in ordered if (r['make'], r['model']) == pair and r['file'] not in seen), None
        )
        if hit is not None:
            chosen.append(dict(hit))
            seen.add(str(hit['file']))
    rest = [r for r in ordered if r['file'] not in seen]
    random.Random(seed).shuffle(rest)
    chosen.extend(dict(r) for r in rest[: max(count - len(chosen), 0)])
    return chosen[:count] if count < len(chosen) else chosen


def read_geotagged(
    folders: Sequence[Path], reader: Callable[[list[Path]], list[dict[str, Any]]] | None = None
) -> list[dict[str, Any]]:
    """Every JPEG under ``folders`` that has a GPS position: ``file`` (the path), ``make``, ``model``, ``lat``, ``lon``."""
    paths = sorted(p for f in folders for p in f.rglob('*.jpg'))
    tags = (reader or _exiftool_reader)(paths)
    out = []
    for path, t in zip(paths, tags, strict=True):
        if t.get('lat') is None or t.get('lon') is None:
            continue
        out.append({'file': str(path), 'make': t.get('make') or '', 'model': t.get('model') or '',
                    'lat': t['lat'], 'lon': t['lon']})  # fmt: skip
    return out


def _exiftool_reader(paths: list[Path]) -> list[dict[str, Any]]:
    from exiftool import ExifToolHelper

    wanted = ['EXIF:Make', 'EXIF:Model', 'Composite:GPSLatitude', 'Composite:GPSLongitude']
    with ExifToolHelper() as helper:
        found = helper.get_tags([str(p) for p in paths], wanted, params=['-n']) if paths else []
    by_file = {Path(f['SourceFile']).resolve(): f for f in found}
    return [
        {
            'make': (f := by_file.get(p.resolve(), {})).get('EXIF:Make'),
            'model': f.get('EXIF:Model'),
            'lat': f.get('Composite:GPSLatitude'),
            'lon': f.get('Composite:GPSLongitude'),
        }
        for p in paths
    ]


def placed_entries() -> list[dict[str, Any]]:
    """One entry per site of ``PLACE_SITES`` times ``PLACED_PER_SITE``, each with the position to write."""
    # a few hundred metres apart, so the photos are not one point
    return [
        {'site': name, 'lat': round(lat + 0.002 * k, 5), 'lon': round(lon + 0.002 * k, 5)}
        for name, lat, lon in PLACE_SITES
        for k in range(PLACED_PER_SITE)
    ]


def gps_tags(lat: float, lon: float) -> dict[str, str | float]:
    return {
        'GPSLatitude': abs(lat),
        'GPSLatitudeRef': 'N' if lat >= 0 else 'S',
        'GPSLongitude': abs(lon),
        'GPSLongitudeRef': 'E' if lon >= 0 else 'W',
    }


# ------------------------------------------------------------------ writing the library (offline)


def _copy_to(src: Path, work: Path, name: str) -> Path:
    dest = work / name
    shutil.copyfile(src, dest)
    return dest


def write_library(
    *,
    work: Path,
    memories: dict[str, Any],
    plan: Sequence[Mapping[str, Any]],
    snapshot: Mapping[str, Any],
    sets: Sets,
    geotagged: Sequence[Mapping[str, Any]],
    spare_fill: Sequence[str],
    fill_root: Path,
    commons_root: Path,
    commons_rows: Sequence[Mapping[str, Any]],
    eligibility: Mapping[str, str | None],
    main_boxes: Mapping[str, list[float] | None],
    meaning_names: Iterable[str],
    taken: Callable[[int, int], str],
    write_tags: Callable[[Path, Mapping[str, Any]], None],
    seed: int,
) -> dict[str, Any]:
    """Copy the extra photos into ``work`` and write ``understand_manifest.json``.

    ``memories`` and ``plan`` are what the memories kit's ``prepare`` and ``plan_library`` returned (the plan is
    in manifest order, so each photo gets the ``source_path`` of its plan entry). Raises ``VocabularyError`` before
    anything is copied when a place has no site or the fixtures have no spare identity.
    """
    if lost := sites_missing_for(snapshot):
        raise VocabularyError(f'places with no site to put a photo at: {lost}')
    need = required_entries(snapshot, sets)
    fixtures = [p['name'] for p in snapshot['people'] if p.get('fixture')]
    photos = [
        {**p, 'source_path': e['path'] if e['source'] != 'commons' else None}
        for p, e in zip(memories['photos'], plan, strict=True)
    ]
    planned = {p['identity'] for p in photos if p['kind'] == 'face'}
    eligible = {i for i, why in eligibility.items() if why is None}
    extra_people = sorted((need['people'] & eligible) - planned)
    names = plan_person_names(
        planned & eligible | set(extra_people),
        need['people'],
        fixtures,
        fixture_hosts(photos),
        seed,
    )
    first = int(memories['series'])
    slots: dict[int, int] = {}

    def add(kind: str, src: Path, suffix: str, series: int | None, **fields: Any) -> dict[str, Any]:
        name = f'{kind[0]}{sum(1 for p in photos if p["kind"] == kind):05d}{suffix}'
        dest = _copy_to(src, work, name)
        if series is not None:
            slot = slots.get(series, 0)
            slots[series] = slot + 1
            write_tags(dest, {'EXIF:DateTimeOriginal': taken(series, slot)})
        entry = {'file': name, 'kind': kind, 'identity': None, 'excluded': False, 'main_box': None,
                 'series': series, **fields}  # fmt: skip
        photos.append(entry)
        return entry

    for i, who in enumerate(extra_people):
        rows = sorted((r for r in commons_rows if r['identity'] == who), key=lambda r: r['path'])
        for row in rows[:NAMES_SERIES_PHOTOS]:
            src = commons_root / row['path']
            add('names', src, src.suffix, first + i // 20, identity=who, path=row['path'],
                main_box=main_boxes.get(row['path']))  # fmt: skip
    cameras = {(g['make'], g['model']) for g in geotagged if g['make'] and g['model']}
    for g in geotagged:
        src = Path(g['file'])
        add(
            'geotagged',
            src,
            src.suffix,
            None,
            make=g['make'],
            model=g['model'],
            lat=g['lat'],
            lon=g['lon'],
        )
    spare = iter(spare_fill)
    uncovered = sorted({(c['make'], c['model']) for c in snapshot['cameras']} - cameras)
    for k, site in enumerate(placed_entries()):
        name = next(spare, None)
        if name is None:
            raise VocabularyError('the fill set has no spare photo left for the places')
        tags: dict[str, Any] = gps_tags(site['lat'], site['lon'])
        fields: dict[str, Any] = {'site': site['site'], 'lat': site['lat'], 'lon': site['lon']}
        if k < len(uncovered):
            make, model = uncovered[k]
            tags |= {'EXIF:Make': make, 'EXIF:Model': model}
            cameras.add((make, model))
            fields |= {'make': make, 'model': model}
        src = fill_root / name
        entry = add('placed', src, src.suffix, first + 100, **fields)
        write_tags(work / entry['file'], tags)
    fill_files = [p['file'] for p in photos if p['kind'] == 'fill']
    albums = [
        {'title': a['title'], 'files': fill_files[i * ALBUM_PHOTOS : (i + 1) * ALBUM_PHOTOS]}
        for i, a in enumerate(snapshot['albums'])
    ]
    keywords = [
        {
            'name': k['name'],
            'files': fill_files[(i * 7) % max(len(fill_files) - KEYWORD_PHOTOS, 1) :][
                :KEYWORD_PHOTOS
            ],
        }
        for i, k in enumerate(snapshot['keywords'])
    ]
    held = Held(
        people=set(names.values()),
        places={(p['kind'], p['name']) for p in snapshot['places']},
        cameras=cameras,
        albums={a['title'] for a in albums},
        keywords={k['name'] for k in keywords},
        meanings=set(meaning_names),
    )
    check = compare_vocabulary(snapshot, held, sets)
    manifest = {
        'seed': seed,
        'photos': photos,
        'person_names': names,
        'albums': albums,
        'keywords': keywords,
        'held': held.as_json(),
        'vocabulary_check': check,
    }
    (work / 'understand_manifest.json').write_text(json.dumps(manifest))
    return manifest


# ------------------------------------------------------------------ making it through the routes (online)


def name_persons(api: Any, manifest: dict[str, Any]) -> dict[str, Any]:
    """Give each identity's person its name from ``person_names`` (``PATCH {L}/people/{id}``).

    An identity's face is its curated reference (``identity_references``), never the face nearest the centre of a
    crowd photo: the manifest must carry the references stamp, and an identity the references refused (no verified
    reference, or none of its photos shows it) is listed in ``not_in_library`` and never named. The person of an
    identity is the one its reference faces vote for (``main_face_person`` of the exclusion kit), not the person in
    the most photos: that would name a co-subject. An identity whose reference face is mapped in fewer than
    ``MIN_PERSON_FACES`` photos cannot get a person by the product's rule (a person is three faces or more), so it
    is listed in ``too_few_faces`` with that count, not as a grouping failure; an identity with enough faces and
    no person is listed in ``not_grouped``; two identities that land on one person are listed in ``clashes`` and
    the later name is not written. A person that already has the name is left alone.
    """
    from scripts.bench import identity_references as refs
    from scripts.bench.library_eval_exclusion import main_face_person
    from src.domain.person_identity import MIN_PERSON_FACES

    refused = refs.require_stamp(manifest)
    named: dict[str, str] = {}
    report: dict[str, Any] = {
        'named': 0,
        'not_in_library': refused,
        'too_few_faces': {},
        'not_grouped': [],
        'clashes': [],
    }
    for identity, name in sorted(manifest['person_names'].items()):
        if identity in refused:
            continue
        faces = [
            p for p in manifest['photos'] if p.get('identity') == identity and p.get('image_id')
        ]
        boxed = sum(1 for p in faces if p.get('main_box'))
        if boxed < MIN_PERSON_FACES:
            report['too_few_faces'][identity] = boxed
            continue
        person, _ = main_face_person(api, faces)
        if person is None:
            report['not_grouped'].append(identity)
        elif person in named:
            report['clashes'].append([identity, named[person]])
        else:
            named[person] = identity
            card = api.get(f'/library/people/{person}')
            if card['name'] != name:
                api.patch(
                    f'/library/people/{person}',
                    {'name': name, 'expected_revision': card['revision']},
                )
            report['named'] += 1
    return report


def make_albums(api: Any, manifest: dict[str, Any]) -> int:
    """One album per entry of ``albums`` holding its photos; an album of that title that exists is reused."""
    from scripts.bench._eval_api import paged

    known = {a['title']: a['album_id'] for a in paged(api, '/library/albums', 'albums')}
    by_file = {p['file']: p['image_id'] for p in manifest['photos'] if p.get('image_id')}
    for album in manifest['albums']:
        album_id = (
            known.get(album['title'])
            or api.post('/library/albums', {'title': album['title']})['album_id']
        )
        ids = [by_file[f] for f in album['files'] if f in by_file]
        if ids:
            api.post(f'/library/albums/{album_id}/photos', {'selection': {'image_ids': ids}})
    return len(manifest['albums'])


def make_keywords(api: Any, manifest: dict[str, Any]) -> int:
    """Tag each entry's photos with its keyword (``POST {L}/media/keywords``, created when missing)."""
    by_file = {p['file']: p['image_id'] for p in manifest['photos'] if p.get('image_id')}
    for entry in manifest['keywords']:
        ids = [by_file[f] for f in entry['files'] if f in by_file]
        if ids:
            api.post(
                '/library/media/keywords', {'selection': {'media_ids': ids}, 'add': [entry['name']]}
            )
    return len(manifest['keywords'])


def place_name(label: str, place_key: str | None) -> str:
    """The name a served place label gives. A first-level region is served as ``<name>, <country>``
    (``understand._places`` and the suggestions), so its name is the label without the country; a town or a
    country is served by its name."""
    if place_key and place_key.startswith('admin1:') and ', ' in label:
        return label.rsplit(', ', 1)[0]
    return label


def served_place_key(item: Mapping[str, Any]) -> str | None:
    """The ``place`` filter value of a suggestion or a chip (the place's key), when it has one."""
    places = (item.get('filter') or {}).get('place') or []
    return places[0] if places else None


PLACE_LEVELS = ('country', 'admin1', 'locality')
UNDERSTAND_ROUTE = '/library/search/understand'


def understood_place(api: Any, name: str) -> set[str]:
    """The place keys the product reads ``name`` as (``GET {L}/search/understand``): a place the library serves under
    another name (a region's common name, such as 'Algarve' for the Faro district) is held when the product understands
    the snapshot's name as it."""
    chips = api.get(UNDERSTAND_ROUTE, q=name).get('chips', [])
    return {
        key for c in chips if c.get('kind') == 'place' for key in c['filter'].get('place') or []
    }


def live_held(api: Any, snapshot: Mapping[str, Any]) -> Held:
    """What the running library serves of the snapshot's names, by the product's own routes: the named people,
    the albums, the keywords, the meanings (none before its first meanings build), the places by the names ``GET {L}/places`` lists at any level (compared folded: the
    product's ids are its own, the snapshot's are RQ1's, and its suggestions do not match an unaccented name) and
    the cameras by the ``camera_model`` facet filtered to the model."""
    from scripts.bench._eval_api import paged

    held = Held(
        people={
            p['name'] for p in paged(api, '/library/people', 'people', named=True) if p['name']
        },
        albums={a['title'] for a in paged(api, '/library/albums', 'albums')},
        keywords={k['name'] for k in paged(api, '/library/keywords', 'keywords')},
        meanings={m['name'] for m in paged(api, '/library/meanings', 'items')},
    )
    # the snapshot's kind is RQ1's: the product may serve a typed name at another level (its 'Tokyo' is a region)
    rows = [
        p for level in PLACE_LEVELS for p in paged(api, '/library/places', 'places', level=level)
    ]
    served = {fold(p['name']) for p in rows}
    served_keys = {p['key'] for p in rows}
    held.places = {
        (p['kind'], p['name'])
        for p in snapshot['places']
        if fold(p['name']) in served or understood_place(api, p['name']) & served_keys
    }
    for cam in snapshot['cameras']:
        facet = api.get(
            '/library/facets', fields=['camera_model'], camera_model=[cam['model']], limit=1
        )
        if any(fold(v['value']) == fold(cam['model']) for v in facet['fields']['camera_model']):
            held.cameras.add((cam['make'], cam['model']))
    return held
