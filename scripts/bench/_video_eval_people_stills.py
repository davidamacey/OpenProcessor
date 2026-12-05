"""Video kit, people row: the stills of each judged person, cut from the person's own clip (``--prepare``).

The judges name people by a letter inside one clip, so the truth holds no photo of any of them, and the two
checks that need the person of a video's face in the photo library (a track joins the person of the same
actor's stills; an exclusion rule on that person) had nothing to look up. This step cuts four stills of each
person who is alone in at least four judged frames with exactly one judged face (a still can then only hold
that person), writes them to the ``people_stills`` folder of the ingest root (the truth folder, or the host
folder ``--ingest-host-root`` names when the API does not see the truth folder) and ``people_stills.json`` into
the truth folder, scans the stills into the library and runs a full people-grouping run. The people row then
finds the library's person of each judged person by those stills, and asks a track to join that person only
where the appearance holds none of the stills' own frames (a still of the same frame would make the join trivial).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from scripts.bench import _video_rubrics as rub
from scripts.bench._eval_api import EXIT_TOO_FEW, group_people, refuse, scan_folder_source
from scripts.bench._video_set_v_input import PEOPLE_STILLS_NAME, truth_rows


if TYPE_CHECKING:
    from scripts.bench._video_eval_ctx import Ctx

STILLS_PER_PERSON: Final = 4
"""The library makes a person of a group of at least three gated faces (``MIN_PERSON_FACES``): one spare."""

MIN_PERSONS: Final = 5
"""Persons with stills below which the checks that need them are too few to mean anything."""

STILLS_FOLDER: Final = 'people_stills'

SOURCE_NAME: Final = 'video-eval-people-stills'

SCAN_TIMEOUT_S: Final = 600.0

GROUP_TIMEOUT_S: Final = 900.0

Person = tuple[str, str]  # (judged video file name, the judge's letter)


def clean_frames(
    frames: list[dict[str, Any]], faces: list[dict[str, Any]]
) -> dict[Person, list[float]]:
    """The times of the judged frames where one letter is the only judged person and one judged face (a face
    of at least the judged minimum size) is the only face, by person."""
    face_count: dict[tuple[str, float], int] = defaultdict(int)
    for f in faces:
        face_count[(f['video'], f['t_s'])] += 1
    clean: dict[Person, list[float]] = defaultdict(list)
    for f in frames:
        if len(f['people']) == 1 and face_count[(f['video'], f['t_s'])] == 1:
            clean[(f['video'], f['people'][0])].append(f['t_s'])
    return {person: sorted(times) for person, times in clean.items()}


def spread(times: list[float], n: int) -> list[float]:
    """``n`` of the sorted ``times``, evenly spread from the first to the last (all of them when fewer)."""
    if len(times) <= n:
        return list(times)
    return [times[round(i * (len(times) - 1) / (n - 1))] for i in range(n)]


def still_file(video: str, letter: str, t_s: float) -> str:
    return f'{Path(video).stem}__{letter}__{round(t_s * 1000):07d}.jpg'


def cut_argv(src: Path, t_s: float, out: Path) -> list[str]:
    """One full-size frame of ``src`` at ``t_s`` as a JPEG."""
    return ['-ss', f'{t_s:.3f}', '-i', str(src), '-frames:v', '1', '-q:v', '2', str(out)]


def prepare_people_stills(ctx: Ctx) -> int:
    """Cut the stills into the folder the API scans (``<ingest root>/people_stills``: on this host the folder
    ``--ingest-host-root`` names, else the truth folder), write ``people_stills.json`` into the truth folder,
    scan the stills into the library and group the people. Exit 3 below ``MIN_PERSONS``."""
    set_v = ctx.need_set_v()
    if ctx.truth is None or ctx.ingest_root is None:
        refuse('--prepare needs --truth and --ingest-root (the truth folder as the API sees it)')
    clean = clean_frames(
        truth_rows(ctx.truth, set_v, 'people_frames'), truth_rows(ctx.truth, set_v, 'people_faces')
    )
    live = {r['video'] for r in truth_rows(ctx.truth, set_v, 'people') if r['live_action']}
    folder = (ctx.ingest_host_root or ctx.truth) / STILLS_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    cut = ctx.run_ffmpeg or (lambda argv: rub.run_ffmpeg(ctx.ffmpeg, argv))
    stills: list[dict[str, Any]] = []
    for (video, letter), times in sorted(clean.items()):
        if video not in live or len(times) < STILLS_PER_PERSON or video not in set_v.paths:
            continue
        for t_s in spread(times, STILLS_PER_PERSON):
            name = still_file(video, letter, t_s)
            cut(cut_argv(set_v.root / set_v.paths[video], t_s, folder / name))
            stills.append({'video': video, 'label': letter, 't_s': t_s, 'file': name})
    (ctx.truth / PEOPLE_STILLS_NAME).write_text(
        json.dumps({'schema': 1, 'stills': stills}, indent=1)
    )
    persons = len({(s['video'], s['label']) for s in stills})
    print(f'{len(stills)} stills of {persons} judged persons written to {folder}')
    scan_folder_source(ctx.api, SOURCE_NAME, f'{ctx.ingest_root}/{STILLS_FOLDER}', SCAN_TIMEOUT_S)
    group_people(ctx.api, GROUP_TIMEOUT_S)
    return 0 if persons >= MIN_PERSONS else EXIT_TOO_FEW
