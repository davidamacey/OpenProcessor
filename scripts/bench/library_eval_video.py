#!/usr/bin/env python3
"""Video evaluation kit (chapter 14, lane EK14): scores every row of the chapter's gate on a live install.

One script, one library per run. Run it on the PE library and again on the MobileCLIP library of video set V
(the encoder is read from ``GET {L}/encoder``, never typed). ``<kit>`` of the gate is::

    .venv/bin/python -I scripts/bench/library_eval_video.py --project <slug> --work <dir> --row <row> \
        [--api http://localhost:4603] [--set-v <manifest>] [--truth <dir>] [--ffmpeg <path>] \
        [--measurements <json>] [--timing] [--prepare | --score]

Rows: see ``--help``. The kit reads; it never fetches, derives or decodes. DV14's fetch and the MS14 and RV
runs are coordinator steps on the GPU (``chapters/14_lanes/INTERFACE.md`` section 17), so the kit reads their
outputs: set V's manifest (DV14's ``video_set_v.json`` in the dataset manifests folder; ``--set-v``), the judged truth folder
(``--truth``) and the measurements file (``--measurements``: the decode-only rates of the engine and of
ffmpeg's NVDEC and the photo engine's rate of the same session). Frames, SSIM, luma and loudness come from the
ffmpeg CLI of the product (``--ffmpeg``; ``ssim``, ``signalstats``, ``ebur128`` and ``ametadata`` filters,
https://ffmpeg.org/ffmpeg-filters.html); Python opens no picture.

Pre-registered, before anything is scored (``chapters/14_video.md`` section 5; a bar is never moved):

* every bar is a ``Threshold`` below with the source row of the chapter; each is judged on its point estimate
  as the chapter writes it (a rate such as 0.85 is the point). The interval of a rate is reported beside the
  verdict, never used to pass or fail it. A sample below ``min_n`` is ``too_few``, a value that cannot be
  computed is ``not_measured``; neither is a pass.
* the speed formulas (``decode_ratio``, ``sample_ratio``, ``predicted_rate``, ``end_to_end_ratio``,
  ``video_minutes_per_wall_minute``) and the loudness and track formulas sit beside the functions that use them;
* the 20 video minutes per wall minute floor is "to confirm from MS14": ``FLOOR_CONFIRMED_FROM_MS14`` stays
  ``False`` until the coordinator writes the value by a change note; the speed row refuses to score before;
* a timing taken while the 1-minute load average is above ``LOAD_AVERAGE_MAX`` is ``void, re-run alone``.

What the kit reads (DV14's formats, read by ``_video_set_v_input``; the coordinator supplies the rest):

* ``--set-v``: DV14's ``video_set_v.json``, checked with its ``validate_manifest``; ``--data-root`` (or
  ``$VIDEO_SET_V_ROOT``) is the folder of the files;
* ``--truth``: DV14's ``<data root>/truth`` (one ``<clip>.json`` per judged clip, ``moment_truth.json``, and the
  judged frames under ``frames/<clip>/``);
* ``--measurements``: ``decode`` (codec_class, engine_fps[], ffmpeg_fps[], load_average[]), ``photo``
  (photos_per_s[]), ``kind_dirs`` (storage bar kind to store folders), ``root_paths`` (a local root's id to its
  folder, for free space), ``erased`` (the names of the videos the coordinator erased) and ``db`` (bytes per video
  hour);
* the wire names of the routes and models are listed in ``NAMES_TO_CONFIRM`` and ``ENGINE_SERIES``;
  ``--check-names`` compares them with the generated contract.

Two-step rows: ``moments --prepare`` ingests the judged frames as photos into the library given as
``--project`` (run it once per encoder); ``moments`` then takes ``--reference-project``. ``highlight
--prepare`` writes the frames, the loudness and the rubric for the vision judge, ``highlight --score`` reads
the judge's answers; ``memories --prepare`` renders memories with clips and measures them, ``memories
--score`` judges the measurements. The kit changes the library only where a row says so: ``exclusion`` makes
a rule and switches it off again, ``trim`` leaves trims on three clips (use a fresh library), ``--prepare``
makes photos or renders.

Exit codes: 0 every check passed; 1 a bar was missed; 3 a sample was too small, a timing void or a value not
measured; 8 a precondition is missing (``_eval_api.EXIT_PRECONDITION``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_api import HttpApi
from scripts.bench._video_set_v_input import load_set_v
from scripts.bench.library_eval_encoder_switch import scan_run
from scripts.datasets._video_set_v_core import DATA_ROOT_ENV


if TYPE_CHECKING:
    from collections.abc import Callable

from scripts.bench._video_eval_bars import BARS, row_exit_code
from scripts.bench._video_eval_ctx import Ctx, HttpFetcher
from scripts.bench._video_eval_names import ROUTE_ENCODER, check_names
from scripts.bench._video_eval_rows_intake import row_decode, row_ingest, row_poster, row_speed
from scripts.bench._video_eval_rows_judged import (
    prepare_highlight,
    prepare_memories,
    row_highlight,
    row_memories,
)
from scripts.bench._video_eval_rows_play import row_motion, row_playback, row_storage, row_trim
from scripts.bench._video_eval_rows_search import (
    prepare_moments,
    reference_path_of,
    row_captions,
    row_exclusion,
    row_moments,
    row_people,
    row_text,
)


ROWS: dict[str, Callable[[Ctx], list[dict[str, Any]]]] = {
    'ingest': row_ingest,
    'poster': row_poster,
    'decode': row_decode,
    'speed': row_speed,
    'moments': row_moments,
    'text': row_text,
    'people': row_people,
    'exclusion': row_exclusion,
    'captions': row_captions,
    'playback': row_playback,
    'motion': row_motion,
    'trim': row_trim,
    'storage': row_storage,
    'highlight': row_highlight,
    'memories': row_memories,
}


PREPARE_ROWS: dict[str, Callable[[Ctx], int]] = {
    'moments': prepare_moments,
    'highlight': prepare_highlight,
    'memories': prepare_memories,
}


ROW_HELP = {
    'ingest': 'every file of set V registered, crafted files refused with their code, erased videos absent, a re-scan adds nothing',
    'poster': 'poster against the ffmpeg frame at its time (SSIM, luma) and the storyboard tile count and cues',
    'decode': 'engine decode-only rate against ffmpeg NVDEC per codec class (reads --measurements)',
    'speed': 'sampled-frame rate, predicted end-to-end rate, the floor and zero copy (reads the engine metrics)',
    'moments': 'recall at 10 against the same judged frames as photos (--prepare builds that library), served moment in span',
    'text': 'planted strings found by text search with the moment within 2 s',
    'people': 'track purity, judged appearances found, tracks joining the stills person, face counts',
    'exclusion': 'a person excluded at hide then block: no video in views or created outputs',
    'captions': 'embedded and sidecar captions served as WebVTT equal to the source; caption words searchable',
    'playback': 'served mode per codec class and browser profile, SDR tags after a transcode, hover preview limits',
    'motion': 'crafted range files refused with their code, good motion photos play, no wrong Live pairs',
    'trim': 'the served trim, a saved copy within one frame, the original unchanged, the trim kept by a re-scan',
    'storage': 'served bars against a walk of the store, free space against df, bucket roots not known',
    'highlight': '--prepare writes frames and loudness for the vision judge; --score reads its answers against the rubric',
    'memories': '--prepare renders memories with clips and measures frames (ssim) and loudness (ebur128); --score judges them',
}


def build_parser() -> argparse.ArgumentParser:
    rows = '\n'.join(f'  {name:<10} {text}' for name, text in ROW_HELP.items())
    ap = argparse.ArgumentParser(
        description=__doc__,
        epilog=f'rows (--row):\n{rows}',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument('--row', choices=sorted(ROWS), help='the gate row to score')
    ap.add_argument('--project', help='the library project (one encoder per run)')
    ap.add_argument('--work', type=Path, help='the work folder (pictures and reports of the run)')
    ap.add_argument('--api', default='http://localhost:4603')
    ap.add_argument('--set-v', type=Path, help="set V's manifest (DV14's video_set_v.json)")
    ap.add_argument(
        '--data-root', type=Path,
        help=f'set V data folder as this host sees it (default ${DATA_ROOT_ENV}, else the manifest folder)',
    )  # fmt: skip
    ap.add_argument(
        '--set-root', help='the folder of set V as the API sees it (the re-scan of the ingest row)'
    )
    ap.add_argument('--ffmpeg', default='ffmpeg', help="the product's ffmpeg (jellyfin-ffmpeg)")
    ap.add_argument(
        '--measurements', type=Path, help='the decode and photo-rate measurements (L-VD1b, MS14)'
    )
    ap.add_argument('--engine-metrics', help="the frame engine's metrics URL")
    ap.add_argument('--store-root', type=Path, help='the store folder the storage row walks')
    ap.add_argument(
        '--truth', type=Path, help='the truth folder of set V (DV14: <data root>/truth)'
    )
    ap.add_argument(
        '--prepare',
        action='store_true',
        help='build what the row scores against (moments: the photo reference library, into --project)',
    )
    ap.add_argument(
        '--score',
        action='store_true',
        help='score what --prepare wrote (the default of a row that has a --prepare)',
    )
    ap.add_argument(
        '--answers',
        type=Path,
        help='highlight --score: the judge answers (default <work>/highlight_answers.jsonl)',
    )
    ap.add_argument('--ingest-root', help='--prepare: the truth folder as the API sees it')
    ap.add_argument(
        '--reference-project',
        help='the reference library prepared by --prepare, for the moment ratio',
    )
    ap.add_argument('--timing', action='store_true', help='three repetitions and the load average')
    ap.add_argument('--bars', action='store_true', help='print every registered bar and exit')
    ap.add_argument('--check-names', type=Path, nargs='?', const=Path('contracts/openapi/curation.json'),
                    help='compare the names the kit reads with the generated contract and exit')  # fmt: skip
    return ap


def bars_table() -> list[dict[str, object]]:
    """The registered bars as plain rows (``--bars`` prints them before anything is scored)."""
    return [asdict(b) for b in BARS]


def _rescan(api: Any, folder: str) -> None:
    scan_run(api, folder)


def _env_root() -> Path | None:
    value = os.environ.get(DATA_ROOT_ENV)
    return Path(value) if value else None


def _build_ctx(ap: argparse.ArgumentParser, args: argparse.Namespace, api: Any, fetch: Any) -> Ctx:
    if not (args.project and args.work):
        ap.error('--row needs --project and --work')
    args.work.mkdir(parents=True, exist_ok=True)
    api = api or HttpApi(args.api, args.project)
    measurements = json.loads(args.measurements.read_text()) if args.measurements else {}
    return Ctx(
        api=api,
        fetch=fetch or HttpFetcher(args.api, args.project),
        set_v=load_set_v(args.set_v, args.data_root or _env_root()) if args.set_v else None,
        work=args.work,
        ffmpeg=args.ffmpeg,
        timing=args.timing,
        measurements=measurements,
        engine_metrics_url=args.engine_metrics,
        rescan=(lambda: _rescan(api, args.set_root)) if args.set_root else None,
        truth=args.truth,
        project=args.project,
        ingest_root=args.ingest_root,
        store_root=args.store_root,
        answers=args.answers,
        ref_api=HttpApi(args.api, args.reference_project) if args.reference_project else None,
        reference_map=reference_path_of(args.work, args.reference_project)
        if args.reference_project
        else None,
    )


def main(argv: list[str] | None = None, api: Any = None, fetch: Any = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.bars:
        print(json.dumps(bars_table(), indent=2))
        return 0
    if args.check_names:
        models = args.check_names.with_name('library_models.json')
        missing = check_names(
            json.loads(args.check_names.read_text()),
            json.loads(models.read_text()) if models.exists() else None,
        )
        print('\n'.join(missing) or 'every name the kit reads is in the contract')
        return 1 if missing else 0
    if not args.row:
        ap.print_help()
        return 0
    if args.prepare and args.score:
        ap.error('--prepare and --score are two runs: give one')
    if args.prepare and args.row not in PREPARE_ROWS:
        ap.error(f'--prepare is not a step of the {args.row} row')
    ctx = _build_ctx(ap, args, api, fetch)
    if args.prepare:
        return PREPARE_ROWS[args.row](ctx)
    rows = ROWS[args.row](ctx)
    report = {
        'row': args.row,
        'encoder': ctx.api.get(ROUTE_ENCODER)['encoder'],
        'timing': ctx.timing,
        'checks': rows,
    }
    (ctx.work / f'video_eval_{args.row}.json').write_text(json.dumps(report, indent=2, default=str))
    for r in rows:
        bar = f', bar {r["op"]} {r["threshold"]}' if 'op' in r else ''
        print(f'{r["bar"]}: {r["verdict"]} (value {r["value"]}{bar})')
    return row_exit_code(rows)


if __name__ == '__main__':
    sys.exit(main())
