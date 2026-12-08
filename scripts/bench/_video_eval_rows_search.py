"""Video kit rows: moments, text, people, exclusion, captions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench._eval_api import ingest, paged, refuse, report_ingest_failures, wait_job
from scripts.bench._video_eval_bars import (
    CAPTION_CUE_MISMATCHES,
    CAPTION_WORDS_FOUND,
    EXCLUSION_BLOCK_LEAKS,
    EXCLUSION_HIDE_LEAKS,
    EXCLUSION_LOCKED_LEAKS,
    EXCLUSION_UNTRACKED_ELIGIBLE,
    JOB_TIMEOUT_S,
    MOMENT_IN_SPAN,
    MOMENT_RECALL_RATIO,
    NATURAL_TEXT_FOUND,
    PEOPLE_ANY_PERSON_FOUND,
    PEOPLE_APPEARANCES,
    PEOPLE_COUNT_MISMATCH,
    PEOPLE_JOIN,
    PEOPLE_PURITY,
    TEXT_FOUND_AT_MOMENT,
    info_row,
    judge_rate,
    judge_threshold,
    ratio,
)
from scripts.bench._video_eval_ctx import Ctx, Item, library_items, library_tiles
from scripts.bench._video_eval_locked import check_locked_video
from scripts.bench._video_eval_names import (
    ROUTE_CAPTION,
    ROUTE_EXCLUSION,
    ROUTE_EXCLUSIONS,
    ROUTE_MEMORIES,
    ROUTE_MEMORY_TIMELINE,
    ROUTE_PEOPLE,
    ROUTE_PERSON,
    ROUTE_PERSON_PHOTOS,
    ROUTE_SEARCH,
    ROUTE_VIDEO_FACE_TRACKS,
    ROUTE_VIDEO_PEOPLE,
)
from scripts.bench._video_set_v_input import (
    PEOPLE_FACES_NAME,
    Copy,
    Cue as SrtCue,
    SetV,
    truth_rows,
)


if TYPE_CHECKING:
    from pathlib import Path


MOMENT_SLACK_S = 2.0  # "with 2 s slack": a served moment may sit this far outside a judged span


TEXT_SLACK_S = 2.0  # "moment within 2 s"


CAPTION_TIME_TOLERANCE_S = 0.001  # "times within 1 ms"


MOMENT_RECALL_K = 10


SEARCH_LIMIT = 50  # tiles read from one search page


APPEARANCE_MIN_OVERLAP = (
    0.5  # a judged appearance is found when served spans cover this share of it
)


CAPTION_PROBE_WORDS = 3  # words per video that no other video's captions hold


CAPTION_PROBE_MIN_LENGTH = 5

# a word is letters of any script (an accent is part of it: "bientôt" is one word, not "bient") and apostrophes
_WORD = re.compile(r"(?:[^\W\d_]|')+")


EXCLUSION_QUERIES = 20  # judged queries searched under a rule


def overlap_s(a0: float, a1: float, b0: float, b1: float) -> float:
    """Seconds two spans share."""
    return max(0.0, min(a1, b1) - max(a0, b0))


def in_span(t_s: float, spans: list[tuple[float, float]], slack_s: float) -> bool:
    """``t_s`` inside a span, or at most ``slack_s`` outside it."""
    return any(start - slack_s <= t_s <= end + slack_s for start, end in spans)


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    """Relevant items in the first ``k`` over ``min(len(relevant), k)``; ``None`` with nothing to find."""
    if not relevant:
        return None
    return len(set(ranked[:k]) & relevant) / min(len(relevant), k)


def mean_of(values: list[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) / len(known) if known else None


def track_purity(
    start: float, end: float, frames: list[dict[str, Any]]
) -> tuple[float, int] | None:
    """(share of the track's judged frames that carry its majority letter, judged frames) for a tracker track
    ``[start, end)``; ``None`` when no judged frame with a person falls in it (RV6's per-track purity)."""
    letters = [f['people'] for f in frames if start <= f['t_s'] < end and f['people']]
    if not letters:
        return None
    counts: dict[str, int] = {}
    for people in letters:
        for letter in set(people):
            counts[letter] = counts.get(letter, 0) + 1
    return max(counts.values()) / len(letters), len(letters)


def appearance_found(
    row: dict[str, Any], spans: list[tuple[str | None, float, float]], person: str | None = None
) -> bool:
    """A judged appearance is found when served spans (of ``person`` when given) cover enough of it.

    A span with ``end == start`` is a point (a face seen in one sample only): it has no length to share, so
    it counts when it lies inside the appearance."""
    mine = [(s, e) for pid, s, e in spans if person in (None, pid)]
    shared = sum(overlap_s(s, e, row['start_s'], row['end_s']) for s, e in mine)
    points = any(s == e and row['start_s'] <= s <= row['end_s'] for s, e in mine)
    return points or bool(shared >= APPEARANCE_MIN_OVERLAP * (row['end_s'] - row['start_s']))


def match_person(still_ids: set[str], photos_by_person: dict[str, set[str]]) -> str | None:
    """The person whose photos hold most of a judged person's stills (``None`` when none holds any)."""
    best, best_n = None, 0
    for pid, photos in photos_by_person.items():
        n = len(still_ids & photos)
        if n > best_n:
            best, best_n = pid, n
    return best


def compare_cues(
    truth: list[SrtCue], served: list[SrtCue], tol_s: float = CAPTION_TIME_TOLERANCE_S
) -> int:
    """Cues of the source that the served track does not repeat: text equal once runs of whitespace are collapsed
    and the ends stripped (a WebVTT track keeps no trailing space), both times within ``tol_s``;
    cues missing or added count too."""
    bad = abs(len(truth) - len(served))
    for (t0, t1, text), (s0, s1, said) in zip(truth, served, strict=False):
        if (
            ' '.join(text.split()) != ' '.join(said.split())
            or abs(t0 - s0) > tol_s
            or abs(t1 - s1) > tol_s
        ):
            bad += 1
    return bad


def probe_words(texts_by_video: dict[str, str]) -> dict[str, list[str]]:
    """Per video the words (``CAPTION_PROBE_WORDS`` of them, at least ``CAPTION_PROBE_MIN_LENGTH`` long)
    that occur in no other video's captions, so a search for the word has one right answer."""
    words = {
        v: {w for w in _WORD.findall(t.lower()) if len(w) >= CAPTION_PROBE_MIN_LENGTH}
        for v, t in texts_by_video.items()
    }
    out: dict[str, list[str]] = {}
    for video, mine in words.items():
        others = set().union(*(w for v, w in words.items() if v != video))
        out[video] = sorted(mine - others)[:CAPTION_PROBE_WORDS]
    return out


def search_tiles(api: Any, q: str) -> list[dict[str, Any]]:
    """The tiles of a library search, best first (photos and videos fused as the product ranks them)."""
    tiles: list[dict[str, Any]] = api.get(ROUTE_SEARCH, q=q, limit=SEARCH_LIMIT)['photos']
    return tiles


def ranked_names(tiles: list[dict[str, Any]], name_of: dict[str, str]) -> list[str]:
    """The distinct names of the tiles ``name_of`` knows, in rank order (a video once, at its best tile)."""
    seen: list[str] = []
    for tile in tiles:
        name = name_of.get(tile['image_id'])
        if name is not None and name not in seen:
            seen.append(name)
    return seen


def video_names(items: dict[str, Item]) -> dict[str, str]:
    """image id to file name, for the video items."""
    return {i.image_id: n for n, i in items.items() if i.tile.get('media_kind') == 'video'}


NO_COPY = 'not measurable: no derived copy'  # a judged original no library clip derives from


@dataclass(frozen=True)
class VideoUnit:
    """A library video as the truth sees it: its item ``key``, the judged original it is a copy of (``origin``)
    and the copy (where its time zero sits on that original)."""

    key: str
    origin: str | None = None
    copy: Copy | None = None

    @property
    def offset_s(self) -> float:
        return self.copy.offset_s if self.copy else 0.0


def video_units(items: dict[str, Item], set_v: SetV | None) -> dict[str, VideoUnit]:
    """image id to :class:`VideoUnit`, for the video items. The truth names judged originals (``.ogv``, ``.mkv``)
    that the library never holds; a derived copy answers to its original through ``SetV.copies``."""
    units: dict[str, VideoUnit] = {}
    for key, item in items.items():
        if item.tile.get('media_kind') != 'video':
            continue
        found = set_v.origins.get(key) if set_v else None
        units[item.image_id] = VideoUnit(key, *found) if found else VideoUnit(key)
    return units


def truth_name(unit: VideoUnit, spans: list[dict[str, Any]]) -> str:
    """The name a ranked video answers to for one query: its judged original when the copy holds some judged
    span of that original (a cut of a film may not), else its own key (right for no query)."""
    if unit.copy is not None and unit.origin is not None:
        mine = [(s['start_s'], s['end_s']) for s in spans if s['video'] == unit.origin]
        if any(unit.copy.covers(start, end) for start, end in mine):
            return unit.origin
    return unit.key


def reference_path_of(work: Path, project: str) -> Path:
    return work / f'reference_{project}.json'


def prepare_moments(ctx: Ctx) -> int:
    """Ingest the judged frames of set V as photos into this (reference) library and record which video
    each belongs to. The moment bar is a ratio to the score of the same queries over these photos."""
    frames = truth_rows(ctx.truth, ctx.set_v, 'frames')
    if ctx.ingest_root is None:
        refuse('--prepare needs --ingest-root (the truth folder as the API sees it)')
    photos = [{'file': f['file'], 'video': f['video']} for f in frames]
    failed = ingest(ctx.api, photos, ctx.ingest_root, 'video_set_v_frames')
    reference_path_of(ctx.work, ctx.project).write_text(
        json.dumps({p['image_id']: p['video'] for p in photos if p.get('image_id')})
    )
    return report_ingest_failures(failed, len(photos))


def not_measurable(set_v: SetV, videos: set[str]) -> dict[str, list[str]]:
    """The check fact that names each judged original of ``videos`` no library clip derives from (empty: no fact)."""
    lost = sorted(videos & set(set_v.without_copy()))
    return {'not_measurable': [f'{v}: {NO_COPY}' for v in lost]} if lost else {}


def row_moments(ctx: Ctx) -> list[dict[str, Any]]:
    """Recall at 10 over the judged queries against the photo reference library; the served moment inside
    a judged span (2 s slack) for the hits that are right. The truth names judged originals; a library video
    answers for its original through the derived copy, and a copy's moment is moved to the original's time."""
    set_v = ctx.need_set_v()
    queries = truth_rows(ctx.truth, set_v, 'moments')
    units = video_units(library_items(ctx.api, library_tiles(ctx.api), set_v), set_v)
    ref_names: dict[str, str] | None = (
        json.loads(ctx.reference_map.read_text()) if ctx.reference_map else None
    )
    video_recalls: list[float | None] = []
    ref_recalls: list[float | None] = []
    in_k = in_n = 0
    for q in queries:
        spans = [sp for sp in q['spans'] if set_v.covering(sp['video'], sp['start_s'], sp['end_s'])]
        relevant = {sp['video'] for sp in spans}
        names = {i: truth_name(u, spans) for i, u in units.items()}
        tiles = search_tiles(ctx.api, q['query'])
        top = ranked_names(tiles, names)[:MOMENT_RECALL_K]
        video_recalls.append(recall_at_k(top, relevant, MOMENT_RECALL_K))
        if ref_names is not None:
            ref_top = ranked_names(search_tiles(ctx.ref_api, q['query']), ref_names)[
                :MOMENT_RECALL_K
            ]
            ref_recalls.append(recall_at_k(ref_top, relevant, MOMENT_RECALL_K))
        for tile in tiles:
            video, moment = names.get(tile['image_id']), tile.get('moment')
            if video in relevant and video in top and moment:
                mine = [(sp['start_s'], sp['end_s']) for sp in spans if sp['video'] == video]
                in_n += 1
                in_k += in_span(
                    moment['t_s'] + units[tile['image_id']].offset_s, mine, MOMENT_SLACK_S
                )
    mean_video, mean_ref = mean_of(video_recalls), mean_of(ref_recalls)
    ref_ratio = (
        ratio(mean_video, mean_ref) if mean_video is not None and mean_ref is not None else None
    )
    n = sum(1 for r in video_recalls if r is not None)
    lost = not_measurable(set_v, {sp['video'] for q in queries for sp in q['spans']})
    return [
        judge_threshold(
            MOMENT_RECALL_RATIO, ref_ratio, n, video_recall10=mean_video, reference_recall10=mean_ref,
            note=None if ref_names is not None else 'no reference library: run --prepare, then --reference-project',
            **lost,
        ),
        judge_rate(MOMENT_IN_SPAN, in_k, in_n, **lost),
    ]  # fmt: skip


def row_text(ctx: Ctx) -> list[dict[str, Any]]:
    """Planted strings found by text search: the video in the first 10 with its moment within 2 s. A planted
    string names the one clip that carries it (the planting manifest); any derived copy that holds it counts
    (its moment moved to the original's time). The judged text of the truth folder is natural text (signs,
    credits): it is reported beside the bar as a diagnostic and never judged by it."""
    set_v = ctx.need_set_v()
    units = video_units(library_items(ctx.api, library_tiles(ctx.api), set_v), set_v)
    planted = truth_rows(ctx.truth, set_v, 'planted_text')
    natural = truth_rows(ctx.truth, set_v, 'natural_text')
    found, anywhere, measured = _text_found(ctx, set_v, units, planted)
    found_n, anywhere_n, measured_n = _text_found(ctx, set_v, units, natural)
    lost = not_measurable(set_v, {r['video'] for r in planted})
    return [
        judge_rate(TEXT_FOUND_AT_MOMENT, found, measured, found_any_moment=anywhere, **lost),
        info_row(
            NATURAL_TEXT_FOUND,
            found_n / measured_n if measured_n else None,
            n=measured_n,
            k=found_n,
            found_any_moment=anywhere_n,
            **not_measurable(set_v, {r['video'] for r in natural}),
        ),
    ]


def _text_found(
    ctx: Ctx, set_v: SetV, units: dict[str, Any], rows: list[dict[str, Any]]
) -> tuple[int, int, int]:
    """(rows found at their moment, rows found anywhere, rows measured) of text rows searched by their string."""
    found = anywhere = measured = 0
    for row in rows:
        want = row['video']
        if want in set_v.copies:
            holders = {c.key for c in set_v.covering(want, row['start_s'], row['end_s'])}
            if not holders:
                continue
        else:
            holders = {want}
        measured += 1
        hits = [
            t
            for t in search_tiles(ctx.api, row['string'])[:MOMENT_RECALL_K]
            if (u := units.get(t['image_id'])) and u.key in holders
        ]
        anywhere += bool(hits)
        found += any(
            t.get('moment')
            and in_span(
                t['moment']['t_s']
                + (units[t['image_id']].offset_s if want in set_v.copies else 0.0),
                [(row['start_s'], row['end_s'])],
                TEXT_SLACK_S,
            )
            for t in hits
        )
    return found, anywhere, measured


def served_spans(api: Any, image_id: str) -> list[tuple[str, float, float]]:
    """(person id, start, end) of every span the people route serves for a video."""
    body = api.get(ROUTE_VIDEO_PEOPLE.format(image_id))
    return [(p['person_id'], s['start_s'], s['end_s']) for p in body['people'] for s in p['spans']]


def face_tracks_of(api: Any, image_id: str) -> list[tuple[str | None, float, float]] | None:
    """(person id or None, start, end) of every face track a video serves, whoever the face is; ``None`` when the
    route answers 404 (a hide rule on a person in the video hides the whole video)."""
    try:
        return [
            (t['person_id'], t['start_s'], t['end_s'])
            for t in paged(
                api, ROUTE_VIDEO_FACE_TRACKS.format(image_id), 'tracks', limit=FACE_TRACKS_PAGE
            )
        ]
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == HTTP_NOT_FOUND:
            return None
        raise


def persons_of_stills(
    api: Any, items: dict[str, Item], judged: list[dict[str, Any]]
) -> dict[str, str]:
    """label to person id: the person whose photos hold the stills the truth names for that label."""
    still_ids: dict[str, set[str]] = {}
    for row in judged:
        for name in row.get('stills', []):
            if name in items:
                still_ids.setdefault(row['label'], set()).add(items[name].image_id)
    photos = {
        p['person_id']: {
            t['image_id'] for t in paged(api, ROUTE_PERSON_PHOTOS.format(p['person_id']), 'photos')
        }
        for p in paged(api, ROUTE_PEOPLE, 'people')
    }
    matched = {label: match_person(ids, photos) for label, ids in still_ids.items()}
    return {label: pid for label, pid in matched.items() if pid is not None}


def _clipped(row: dict[str, Any], copy: Copy) -> dict[str, Any]:
    """A judged appearance as the part of it a cut copy holds (a whole copy holds all of it)."""
    end = row['end_s'] if copy.end_s is None else min(row['end_s'], copy.end_s)
    return {**row, 'start_s': max(row['start_s'], copy.offset_s), 'end_s': end}


FACE_TRACKS_PAGE = 200  # the face-tracks route's largest page


HTTP_NOT_FOUND = 404


HIDDEN = 'not measurable: hidden by a rule (the face-tracks route answers 404)'


def row_people(ctx: Ctx) -> list[dict[str, Any]]:
    """Purity of the tracker's tracks, judged appearances found, tracks joining the person of the same actor's
    stills, and each such person's face count equal to stills plus exemplars.

    The truth names judged originals; every library copy of one is scored on its own, its served spans moved
    to the original's time (a cut of a film starts after the film's start).

    Appearances found and joins are scored on every face track a video's face-tracks route serves (a track no
    person holds yet still covers an appearance; only a track whose person is the stills' person joins). A
    video that route answers 404 for (a hide rule on a person in it) is named not measurable, not scored as
    having no tracks. Purity and the face count stay on the people route: each span it serves is one
    placed track. Purity is counted per track as RV6 does (share of the track's judged frames carrying its majority
    letter); the bar is judged on the mean over tracks and the minimum over tracks is reported beside it."""
    set_v = ctx.need_set_v()
    judged = truth_rows(ctx.truth, set_v, 'people')
    items = library_items(ctx.api, library_tiles(ctx.api), set_v)
    person_of = persons_of_stills(ctx.api, items, judged)
    originals = {r['video'] for r in judged}
    tracks: dict[str, list[tuple[str | None, float, float]]] = {}
    hidden: list[str] = []
    for v in sorted(originals):
        for c in set_v.copies.get(v, ()):
            if c.key not in items:
                continue
            found_tracks = face_tracks_of(ctx.api, items[c.key].image_id)
            if found_tracks is None:
                hidden.append(f'{c.key}: {HIDDEN}')
            else:
                tracks[c.key] = [
                    (pid, s + c.offset_s, e + c.offset_s) for pid, s, e in found_tracks
                ]
    served: dict[str, list[tuple[str, float, float]]] = {
        key: [
            (pid, start + c.offset_s, end + c.offset_s)
            for pid, start, end in served_spans(ctx.api, items[key].image_id)
        ]
        for v in sorted(originals)
        for c in set_v.copies.get(v, ())
        if (key := c.key) in tracks
    }
    frames = truth_rows(ctx.truth, set_v, 'people_frames')
    purities = [
        p
        for v in sorted(originals)
        for c in set_v.copies.get(v, ())
        if c.key in served
        for _, start, end in served[c.key]
        if (p := track_purity(start, end, [f for f in frames if f['video'] == v])) is not None
    ]
    live = [
        (_clipped(r, c), c.key)
        for r in judged
        if r['live_action']
        for c in set_v.covering(r['video'], r['start_s'], r['end_s'])
        if c.key in tracks and c.upright
    ]
    faces = _face_frames(ctx, set_v)
    visible = [(r, key) for r, key in live if _has_judged_face(r, faces)]
    found = sum(appearance_found(r, tracks[key]) for r, key in visible)
    joinable = [(r, key) for r, key in visible if r['label'] in person_of and not _holds_a_still(r)]
    joined = sum(appearance_found(r, tracks[key], person_of[r['label']]) for r, key in joinable)
    mismatched = _face_count_mismatches(ctx.api, person_of)
    lost = not_measurable(set_v, originals)
    if hidden:
        lost = {'not_measurable': [*lost.get('not_measurable', []), *hidden]}
    return [
        judge_threshold(
            PEOPLE_PURITY, sum(p for p, _ in purities) / len(purities) if purities else None, len(purities),
            min_track_purity=min((p for p, _ in purities), default=None), **lost,
        ),
        judge_rate(PEOPLE_APPEARANCES, found, len(visible), **lost, **_faces_note(ctx)),
        {
            'bar': PEOPLE_ANY_PERSON_FOUND,
            'verdict': 'info',
            'n': len(live),
            'k': sum(appearance_found(r, tracks[key]) for r, key in live),
        },
        judge_rate(PEOPLE_JOIN, joined, len(joinable), **lost),
        judge_threshold(PEOPLE_COUNT_MISMATCH, len(mismatched), len(person_of), persons=mismatched[:10], **lost),
    ]  # fmt: skip


def _face_frames(ctx: Ctx, set_v: SetV) -> dict[str, list[float]]:
    """video file name to the times of its judged frames that hold a face a judge named (>= 40 px)."""
    frames: dict[str, list[float]] = {}
    for f in truth_rows(ctx.truth, set_v, 'people_faces'):
        frames.setdefault(f['video'], []).append(f['t_s'])
    return frames


def _has_judged_face(row: dict[str, Any], faces: dict[str, list[float]]) -> bool:
    """A judged appearance holds a judged face when a frame of its span (start inclusive, end exclusive) has one.
    The judges name people by letter and faces by their own identities, so which letter owns the face is not
    known: a frame with a face makes every appearance that holds the frame eligible."""
    return any(row['start_s'] <= t < row['end_s'] for t in faces.get(row['video'], ()))


def _holds_a_still(row: dict[str, Any]) -> bool:
    """The appearance holds a frame one of its person's stills was cut from: a track there would join its own still."""
    return any(row['start_s'] <= t < row['end_s'] for t in row.get('still_times', ()))


def _faces_note(ctx: Ctx) -> dict[str, str]:
    """Why the appearances bar has nothing to score when the truth folder has no judged faces."""
    if ctx.truth is not None and (ctx.truth / PEOPLE_FACES_NAME).is_file():
        return {}
    return {
        'note': f'the truth folder has no {PEOPLE_FACES_NAME}: no appearance is known to show a face'
    }


def _face_count_mismatches(api: Any, person_of: dict[str, str]) -> list[str]:
    """Persons whose served face count is not their still photos plus one exemplar per video span. The
    exemplars are read in every video the person's photos list holds, not only the copies of a judged
    original: a Live Photo or motion clip is a video of the library with exemplars of its own."""
    bad = []
    for label, pid in person_of.items():
        photos = list(paged(api, ROUTE_PERSON_PHOTOS.format(pid), 'photos'))
        stills = sum(1 for t in photos if t.get('media_kind') != 'video')
        exemplars = sum(
            1
            for t in photos
            if t.get('media_kind') == 'video'
            for p, _, _ in served_spans(api, t['image_id'])
            if p == pid
        )
        if api.get(ROUTE_PERSON.format(pid))['face_count'] != stills + exemplars:
            bad.append(label)
    return bad


def _leaks(names_seen: set[str], truth_videos: set[str]) -> int:
    return len(names_seen & truth_videos)


def _tile_names(tiles: list[dict[str, Any]], names: dict[str, str]) -> set[str]:
    return {names[t['image_id']] for t in tiles if t['image_id'] in names}


def _view_names(ctx: Ctx, names: dict[str, str], queries: list[str]) -> tuple[set[str], int]:
    """The videos any view still shows under a rule: timeline, the judged searches, every person's list."""
    api = ctx.api
    seen = _tile_names(library_tiles(api), names)
    inspected = len(seen)
    for q in queries:
        seen |= _tile_names(search_tiles(api, q), names)
    for p in paged(api, ROUTE_PEOPLE, 'people'):
        seen |= _tile_names(
            list(paged(api, ROUTE_PERSON_PHOTOS.format(p['person_id']), 'photos')), names
        )
    return seen, inspected


def _created_names(
    ctx: Ctx, items: dict[str, Item], names: dict[str, str]
) -> tuple[set[str], int, list[str]]:
    """The videos memories (their timelines and clips) and highlights hold, how many shots were read, and
    the videos used there that are not analysed."""
    api = ctx.api
    seen: set[str] = set()
    unanalysed: list[str] = []
    shots = 0
    for card in paged(api, ROUTE_MEMORIES, 'memories'):
        for shot in api.get(ROUTE_MEMORY_TIMELINE.format(card['memory_id']))['timeline']['items']:
            shots += 1
            name = names.get(shot['image_id'])
            if name is not None:
                seen.add(name)
                if items[name].detail.get('analysis', {}).get('state') != 'done':
                    unanalysed.append(name)
    return seen, shots, unanalysed


def _locked_row(
    ctx: Ctx, items: dict[str, Item], names: dict[str, str], queries: list[str]
) -> dict[str, Any]:
    """The locked-video leak bar: one analysed video moved into the owner's locked folder, then what a key lists."""
    if ctx.owner_session is None:
        return judge_threshold(
            EXCLUSION_LOCKED_LEAKS, None,
            note='needs the library owner: pass --owner-email and --owner-password-file',
        )  # fmt: skip
    done = sorted(
        n for n, i in items.items() if i.tile.get('media_kind') == 'video'
        and i.detail.get('analysis', {}).get('state') == 'done'
    )  # fmt: skip
    if not done:
        return judge_threshold(EXCLUSION_LOCKED_LEAKS, None, note='no analysed video to lock')
    video = items[done[0]]
    views = {
        'timeline': lambda: _tile_names(library_tiles(ctx.api), names),
        'search': lambda: {
            n for q in queries for n in _tile_names(search_tiles(ctx.api, q), names)
        },
        'memories': lambda: _created_names(ctx, items, names)[0],
    }
    facts = check_locked_video(
        ctx.owner_session(), ctx.project, ctx.api, video.image_id, views, video.name
    )
    if not facts.confirmed:
        return judge_threshold(
            EXCLUSION_LOCKED_LEAKS, None,
            note=f'{video.name}: the owner session did not read annotations.locked true after the move',
        )  # fmt: skip
    return judge_threshold(
        EXCLUSION_LOCKED_LEAKS, len(facts.leaked_on), facts.surfaces, file=video.name, leaked_on=facts.leaked_on
    )  # fmt: skip


def row_exclusion(ctx: Ctx) -> list[dict[str, Any]]:
    """One person excluded at ``hide`` then ``block``: no video of theirs in the views (hide) or in a created
    output (both levels); a video not yet analysed is not in one while the rule exists."""
    set_v = ctx.need_set_v()
    judged = truth_rows(ctx.truth, set_v, 'people')
    queries = [q['query'] for q in truth_rows(ctx.truth, set_v, 'moments')][:EXCLUSION_QUERIES]
    items = library_items(ctx.api, library_tiles(ctx.api), set_v)
    names = video_names(items)
    person_of = persons_of_stills(ctx.api, items, judged)
    if not person_of:
        refuse('no judged person has stills the library groups into a person: nothing to exclude')
    label, person = sorted(person_of.items())[0]
    truth_videos = {
        c.key
        for v in {r['video'] for r in judged if r['label'] == label}
        for c in set_v.copies.get(v, ())
    }
    if not truth_videos:
        refuse(f'the videos of judged person {label}: {NO_COPY}; nothing to exclude')
    created = ctx.api.post(
        ROUTE_EXCLUSIONS,
        {'subject_kind': 'person', 'subject': {'person_id': person}, 'level': 'hide'},
    )
    rule = created['rule']
    try:
        if created.get('sweep_job_id'):
            wait_job(ctx.api, created['sweep_job_id'], JOB_TIMEOUT_S)
        view, inspected = _view_names(ctx, names, queries)
        hide_made, hide_shots, hide_unanalysed = _created_names(ctx, items, names)
        blocked = ctx.api.patch(
            ROUTE_EXCLUSION.format(rule['rule_id']),
            {'level': 'block', 'expected_revision': rule['revision']},
        )
        block_made, block_shots, block_unanalysed = _created_names(ctx, items, names)
    finally:
        latest = ctx.api.get(ROUTE_EXCLUSION.format(rule['rule_id']))
        ctx.api.patch(
            ROUTE_EXCLUSION.format(rule['rule_id']),
            {'enabled': False, 'expected_revision': latest['revision']},
        )
    created_leaks = _leaks(hide_made, truth_videos) + _leaks(block_made, truth_videos)
    shots = hide_shots + block_shots
    return [
        judge_threshold(EXCLUSION_HIDE_LEAKS, _leaks(view, truth_videos), inspected, label_videos=len(truth_videos)),
        judge_threshold(EXCLUSION_BLOCK_LEAKS, created_leaks, shots, level_after_patch=blocked['level']),
        judge_threshold(EXCLUSION_UNTRACKED_ELIGIBLE, len(hide_unanalysed) + len(block_unanalysed), shots),
        _locked_row(ctx, items, names, queries),
    ]  # fmt: skip


def _webvtt() -> Any:
    try:
        import webvtt
    except ModuleNotFoundError:
        refuse(
            'the captions row reads WebVTT and SubRip with webvtt-py, which is not installed in this environment'
        )
    return webvtt


def _cues(document: Any) -> list[SrtCue]:
    """(start, end, text) of each caption of a webvtt-py document; times in seconds from the millisecond fields."""
    return [
        (c.start_in_milliseconds / 1000, c.end_in_milliseconds / 1000, c.text)
        for c in document.captions
    ]


def vtt_cues(text: str) -> list[SrtCue]:
    """Cues of a WebVTT text (webvtt-py 0.8.0 ``from_string``; the whole-second ``*_in_seconds`` drop the
    fractions, so the millisecond fields are read)."""
    return _cues(_webvtt().from_string(text))


def row_captions(ctx: Ctx) -> list[dict[str, Any]]:
    """Every caption source of set V served as WebVTT whose cues equal the source, and its words searchable."""
    set_v = ctx.need_set_v()
    items = library_items(ctx.api, library_tiles(ctx.api), ctx.set_v)
    read_vtt = ctx.vtt_cues or vtt_cues
    bad = compared = 0
    texts: dict[str, str] = {}
    for f in set_v.of_kind('clip'):
        if not f.caption_truth or f.name not in items:
            continue
        item = items[f.name]
        tracks = item.detail.get('captions', [])
        for source, truth in f.caption_truth:
            track = next((t for t in tracks if t.get('source') == source), None)
            served = (
                read_vtt(
                    ctx.fetch.get_text(ROUTE_CAPTION.format(item.image_id, track['caption_id']))
                )
                if track
                else []
            )
            bad += compare_cues(list(truth), served)
            compared += len(truth)
            texts[f.name] = texts.get(f.name, '') + ' ' + ' '.join(t for _, _, t in truth)
    found = probed = 0
    for video, words in probe_words(texts).items():
        for word in words:
            probed += 1
            found += (
                video
                in ranked_names(search_tiles(ctx.api, word), video_names(items))[:MOMENT_RECALL_K]
            )
    return [
        judge_threshold(CAPTION_CUE_MISMATCHES, bad, compared),
        judge_rate(CAPTION_WORDS_FOUND, found, probed),
    ]
