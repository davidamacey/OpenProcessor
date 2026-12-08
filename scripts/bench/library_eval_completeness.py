#!/usr/bin/env python3
"""Chapter 9 evaluation of the library's completeness features on public data (lane EK9).

    # (faces, regions and text are made from --inputs, a JSON of fetched public rows with their licences; the faces
    # set also needs --detections <json> or --detect-live <api>: the selector, run at the test wave)
    # once: the public sets, each deterministic from --seed, each with <work>/<set>/manifest.json (sources,
    # licences, SHA-256 of every file) and the truth the rows score against
    python -I scripts/bench/library_eval_completeness.py --prepare --work <dir> \
        --data-root <folder holding the public sets> [--set <name> ...|all] [--seed 0]

    # the rows of the gate (section 5 of the chapter file), one library per --project (a PE and a MobileCLIP one)
    .venv/bin/python scripts/bench/library_eval_completeness.py --work <dir> --project <slug> \
        [--project <slug2>] [--edited-project <slug>] --row folders|saved_search|colour|cleanup|edited|faces_drawn|regions|places|text|formats|imports|health|all

    # the edited-copy cut of one encoder from the stored cosines (the coordinator dumps them at the stage 1 wave)
    .venv/bin/python scripts/bench/library_eval_completeness.py --cosines <json of {class: [values]}>

    # every registered bar, then stop
    .venv/bin/python scripts/bench/library_eval_completeness.py --bars

Every bar is in ``ROW_BARS`` below, written before anything is scored; a row with no bar raises. The sets read
only public data on disk; every write is inside ``--work`` (``_eval_sets_ch9.WorkTree``). Exit codes: 0 all
pass, 1 a bar missed, 3 too few to judge, 8 a precondition or a verdict that waits for something (the judge).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import (
    _eval_fetch_ch9 as fetcher,
    _eval_rows_intake as intake_rows,
    _eval_rows_library as library_rows,
    _eval_rows_tidy as tidy_rows,
    _eval_sets_ch9 as sets,
    _eval_sets_edited as edited_sets,
    _eval_sets_import as import_sets,
    _eval_sets_media as media_sets,
    _eval_sets_people_text as people_sets,
)
from scripts.bench._eval_api import EXIT_PRECONDITION, Bar, HttpApi, exit_code
from scripts.bench._eval_run_ch9 import ImmichConfig, Run, UnregisteredBarError
from scripts.lib import api_auth


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

ROWS = (
    'folders', 'saved_search', 'colour', 'cleanup', 'edited', 'faces_drawn', 'regions', 'places',
    'text', 'formats', 'imports', 'health',
)  # fmt: skip

# Bars of the gate rows (chapter file section 5). Interval bounds follow the library kit's way: the rate must
# reach the point and its one-sided 95 % Clopper-Pearson bound the bound.
GATE_COLOURS = tidy_rows.EXPECTED_COLOURS  # "at least 9 of 11 colours"
ROW_BARS: dict[str, tuple[Bar, ...]] = {
    # every folder's count equals the grouped count over stored keys; opening a folder lists exactly its photos
    'folders': (
        Bar('folder_count_differences', 0.0, 1.0, 'upper', 20),
        Bar('folder_list_differences', 0.0, 1.0, 'upper', 20),
    ),
    # a saved search reopened gives the same first 50 photos, on each encoder
    'saved_search': (Bar('saved_search_same_first_50', 1.0, 0.70, 'lower', 10),),
    # per colour at least 0.80 of the first 50 judged prominent; at least 9 of 11 colours
    'colour': (
        Bar('colour_prominent_in_first_50', 0.80, 0.0, 'lower', 50),
        Bar('colours_passing', 9 / GATE_COLOURS, 0.0, 'lower', GATE_COLOURS),
    ),
    # a category's count equals its list and its bytes the sum over it; a 200-stack merge is undone exactly;
    # no edited_copy stack is merged; the keeper carries the union on 50 scripted stacks
    'cleanup': (
        Bar('cleanup_count_differences', 0.0, 1.0, 'upper', 3),
        Bar('cleanup_bytes_differences', 0.0, 1.0, 'upper', 3),
        Bar('cleanup_merge_undone_exactly', 1.0, 0.0, 'lower', 200),
        Bar('cleanup_edited_copy_stacks_merged', 0.0, 1.0, 'upper', 1),
        Bar('cleanup_keeper_union_misses', 0.0, 0.06, 'upper', 50),
    ),
    # at least 0.95 of pairs stacked; at most 0.02 of burst frames stacked as edited_copy; every edit of a
    # burst frame stacked with its own frame; both encoders
    'edited': (
        Bar('edited_pairs_stacked', 0.95, 0.90, 'lower', 150),
        Bar('edited_burst_frames_stacked_as_edited_copy', 0.02, 0.04, 'upper', 100),
        Bar('edited_burst_edits_with_their_own_frame', 1.0, 0.90, 'lower', 30),
    ),
    # of 50 public faces the detector misses, a drawn box gets a face with a vector for at least 0.90, and
    # every drawn face stays with its person after a regrouping run
    'faces_drawn': (
        Bar('drawn_faces_with_vector', 0.90, 0.80, 'lower', 50),
        Bar('drawn_faces_kept_with_person_after_regrouping', 1.0, 0.93, 'lower', 50),
    ),
    # regions written for 100 named faces, read into a new library, give the same names for at least 0.99
    'regions': (Bar('region_names_read', 0.99, 0.95, 'lower', 100),),
    # note RN9a's bar: at least 35 % of the 2,000 public geotagged photos have a point within 100 m (the 1 km
    # share, the hand check and the load are measured by the lane's own bench, not by a route)
    'places': (Bar('places_with_a_point_within_100_m', 0.35, 0.33, 'lower', 2_000),),
    # a labelled line (TextOCR words grouped into lines) is found when a served line holds its text and covers at
    # least half of its box; at least 0.90 of the lines
    'text': (Bar('text_lines_found', 0.90, 0.85, 'lower', 300),),
    # every format's public sample ingests with 0 failures
    'formats': (Bar('format_samples_failed', 0.0, 0.2, 'upper', 15),),
    # times, albums, favourites, descriptions and locations match the source for at least 0.99 of the items; a
    # second run changes nothing; a source change is applied; a person's change is kept
    'imports': (
        Bar('import_capture_times_match', 0.99, 0.97, 'lower', 500),
        Bar('import_albums_match', 0.99, 0.97, 'lower', 500),
        Bar('import_favourites_match', 0.99, 0.97, 'lower', 500),
        Bar('import_descriptions_match', 0.99, 0.97, 'lower', 500),
        Bar('import_locations_match', 0.99, 0.97, 'lower', 500),
        Bar('import_second_run_changes', 0.0, 1.0, 'upper', 500),
        Bar('import_source_change_applied', 1.0, 0.0, 'lower', 10),
        Bar('import_person_change_kept', 1.0, 0.0, 'lower', 10),
    ),
    # a planted unknown file, a removed original and a flipped byte are each reported once; a repeat of a
    # stored photo is not; a second run adds nothing; a repaired fault is marked resolved; a photo saved over in place
    # is the same photo refreshed (same image id, library no larger) and has no finding
    'health': (
        Bar('health_faults_reported_once', 1.0, 0.0, 'lower', 3),
        Bar('health_repeat_reported', 0.0, 1.0, 'upper', 1),
        Bar('health_second_run_new_findings', 0.0, 1.0, 'upper', 1),
        Bar('health_faults_resolved', 1.0, 0.0, 'lower', 3),
        Bar('health_edit_refreshed', 1.0, 0.0, 'lower', 1),
        Bar('health_edit_second_photo', 0.0, 1.0, 'upper', 1),
        Bar('health_edit_finding', 0.0, 1.0, 'upper', 1),
    ),
}

ROW_FUNCS: dict[str, Callable[[Run, Mapping[str, Bar]], list[dict[str, Any]]]] = {
    'folders': library_rows.row_folders,
    'saved_search': library_rows.row_saved_search,
    'colour': tidy_rows.row_colour,
    'cleanup': tidy_rows.row_cleanup,
    'edited': library_rows.row_edited,
    'faces_drawn': intake_rows.row_faces_drawn,
    'regions': intake_rows.row_regions,
    'places': intake_rows.row_places,
    'text': intake_rows.row_text,
    'formats': intake_rows.row_formats,
    'imports': intake_rows.row_imports,
    'health': library_rows.row_health,
}

COCO_2K_LIST = Path('op-bench-v1/manifests/coco2k.txt')
COCO_2K_ROOT = Path('op-bench-v1')
VAL_PHOTOS = Path('coco_val2017/val2017')
VIDEO_CLIPS = Path('video_testset_public')
BURST_CLIPS = (
    'jellyfin_1080p_avc_3M.mp4',
    'derived_hevc_hev1_1080p.mp4',
    'jellyfin_4k_hevc10_40M.mp4',
)
FORMAT_PHOTO_EXTENSIONS = (
    'jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp', 'tif', 'tiff', 'avif', 'jp2', 'j2k', 'mpo', 'insp', 'psd'
)  # fmt: skip
COCO_SOURCE = sets.Source(
    'coco',
    'https://cocodataset.org/#download',
    'images: Flickr terms of use, per-image Creative Commons licences; annotations CC BY 4.0',
    'COCO 2017 photos from the public download, unchanged',
)
VIDEO_SOURCE = sets.Source(
    'jellyfin-test-videos',
    'https://repo.jellyfin.org/test-videos/',
    'CC BY-SA 4.0 (as recorded in the video_testset manifest)',
    'public test clips; frames cut with OpenCV',
)
# Photos of the val2017 pool each set takes (disjoint: a library holding two sets must not see equal bytes twice).
POOL_SLICES = {
    'edited': edited_sets.EDITED_BASE_PHOTOS,
    'health': sets.HEALTH_PHOTOS + 1,
    'takeout': import_sets.IMPORT_PHOTOS,
    'formats': len(FORMAT_PHOTO_EXTENSIONS),
    'motion': media_sets.MOTION_GOOD + len(media_sets.CRAFTED) + 1,
}
PREPARED = ('folders', 'edited', 'health', 'takeout', 'immich', 'formats', 'motion')
FROM_INPUTS = (
    'faces',
    'regions',
    'text',
    'panorama',
)  # made from a JSON of fetched public rows (--inputs)
MOTION_CLIP_SECONDS = '1.5'
FFMPEG_TIMEOUT_SECONDS = 120
FETCH_FOLDER = '_fetch'
FETCH_KINDS = (
    'faces',
    'text',
    'regions',
    'panorama',
    'formats',
)  # each fills the inputs entry of its name
DEFAULT_API = 'http://localhost:4603'
DEFAULT_TIMEOUT = 600.0


def bars_for(row: str) -> tuple[Bar, ...]:
    """The registered bars of ``row``; a row with none raises (nothing is scored without a bar)."""
    bars = ROW_BARS.get(row)
    if not bars:
        raise UnregisteredBarError(f'row {row!r} has no registered bar')
    return bars


def bars_by_name(row: str) -> dict[str, Bar]:
    return {b.name: b for b in bars_for(row)}


def registered() -> dict[str, Any]:
    """Every bar a verdict is judged against, as the run prints it before scoring."""
    return {'bars': {r: [dataclasses.asdict(b) for b in bars] for r, bars in ROW_BARS.items()}}


@dataclass(frozen=True)
class Inputs:
    """The public files on disk the sets are made from."""

    data_root: Path

    def coco_2k(self) -> list[Path]:
        lines = (self.data_root / COCO_2K_LIST).read_text().split()
        return sorted(self.data_root / COCO_2K_ROOT / line for line in lines)

    def val_pool(self) -> list[Path]:
        """The val2017 photos that are not among the 2,000 of the folders set (by file name)."""
        taken = {p.name for p in self.coco_2k()}
        return sorted(p for p in (self.data_root / VAL_PHOTOS).glob('*.jpg') if p.name not in taken)

    def bursts(self) -> list[edited_sets.VideoSource]:
        return [
            edited_sets.VideoSource(self.data_root / VIDEO_CLIPS / n, VIDEO_SOURCE.name)
            for n in BURST_CLIPS
        ]


def cut_clip(inputs: Inputs, tree: sets.WorkTree) -> Path:
    """A short public clip for the motion photos (ffmpeg stream copy of the first seconds of a burst clip)."""
    import subprocess

    dest = tree.under('_scratch', 'clip.mp4')
    dest.parent.mkdir(parents=True, exist_ok=True)
    source = inputs.data_root / VIDEO_CLIPS / BURST_CLIPS[0]
    subprocess.run(  # nosec B603 B607  fixed argv list, no shell, a clip of the public set
        [
            'ffmpeg',
            '-y',
            '-v',
            'error',
            '-t',
            MOTION_CLIP_SECONDS,
            '-i',
            str(source),
            '-an',
            '-c:v',
            'copy',
            str(dest),
        ],
        check=True,
        timeout=FFMPEG_TIMEOUT_SECONDS,
    )
    return dest


def make_set(
    name: str,
    tree: sets.WorkTree,
    inputs: Inputs,
    slices: Mapping[str, list[Path]],
    exif: sets.Exif,
    seed: int,
    given: Mapping[str, tuple[Path, sets.Source]] | None = None,
) -> dict[str, Any]:
    if name == 'folders':
        return sets.make_folders(tree, inputs.coco_2k(), COCO_SOURCE, seed)
    if name == 'edited':
        return edited_sets.make_edited(
            tree, slices['edited'], inputs.bursts(), [COCO_SOURCE, VIDEO_SOURCE], exif, seed=seed
        )
    if name == 'takeout':
        return import_sets.make_takeout(tree, slices['takeout'], COCO_SOURCE, seed)
    if name == 'immich':
        return import_sets.make_immich(tree, slices['takeout'], COCO_SOURCE, seed)
    if name == 'formats':
        by_ext = dict(zip(FORMAT_PHOTO_EXTENSIONS, slices['formats'], strict=True))
        return media_sets.make_formats(tree, by_ext, given or {}, COCO_SOURCE, seed)
    if name == 'motion':
        clip = cut_clip(inputs, tree)
        return media_sets.make_motion(
            tree, slices['motion'], clip, [COCO_SOURCE, VIDEO_SOURCE], exif, seed
        )
    *photos, unknown = slices['health']
    return sets.make_health(tree, photos, unknown, COCO_SOURCE, seed)


def given_formats(spec: Mapping[str, Any]) -> dict[str, tuple[Path, sets.Source]]:
    """The fetched public samples (jxl, svg, heic) the formats set keeps as they are, from ``--inputs``."""
    rows = spec.get('formats', {}).get('given', {})
    return {ext: (Path(r['path']), source_of(r)) for ext, r in rows.items()}


def source_of(row: Mapping[str, Any]) -> sets.Source:
    return sets.Source(**row['source'])


def make_from_inputs(
    name: str,
    tree: sets.WorkTree,
    spec: Mapping[str, Any],
    args: argparse.Namespace,
    exif: sets.Exif,
) -> dict[str, Any]:
    """The faces, regions and text sets, made from a JSON of fetched public files (each row names its source)."""
    if name == 'faces':
        rows = spec['candidates']
        if args.detect_live:
            found = people_sets.live_detections(
                args.detect_live, rows, api_auth.headers_for(args.detect_live, args)
            )
        elif args.detections:
            found = json.loads(args.detections.read_text())
        else:
            raise SystemExit(
                'the faces set needs --detections <json> or --detect-live <api base url>'
            )
        missed = people_sets.select_missed_faces(rows, found)
        pool = {r['file']: Path(r['path']) for r in rows}
        return people_sets.make_faces(
            tree, pool, missed, {r['file']: source_of(r) for r in rows}, args.seed
        )
    if name == 'panorama':
        return media_sets.make_panoramas(tree, spec['files'], exif, args.seed)
    if name == 'regions':
        rows = [{**r, 'path': Path(r['path'])} for r in spec['rows']]
        return people_sets.make_regions(
            tree, rows, {Path(r['path']).name: source_of(r) for r in spec['rows']}, exif, args.seed
        )
    annotations = json.loads(Path(spec['annotations']).read_text())
    images = spec['images']
    picked = people_sets.pick_text_photos(annotations, seed=args.seed, available=set(images))
    return people_sets.make_text(
        tree,
        picked,
        {i: Path(images[i]['path']) for i in picked},
        {i: source_of(images[i]) for i in picked},
        args.seed,
    )


def prepare(
    tree: sets.WorkTree, inputs: Inputs, wanted: Sequence[str], args: argparse.Namespace
) -> dict[str, Any]:
    """Make the named sets; the answer is each set's file count and source names."""
    seed = args.seed
    slices = sets.slice_pool(inputs.val_pool(), POOL_SLICES, seed)
    spec = json.loads(args.inputs.read_text()) if args.inputs else {}
    done: dict[str, Any] = {}
    with sets.ExifToolSession() as exif:
        for name in wanted:
            if name in FROM_INPUTS:
                if name not in spec:
                    raise SystemExit(f'the {name} set needs --inputs <json> with a {name!r} entry')
                manifest = make_from_inputs(name, tree, spec[name], args, exif)
            else:
                manifest = make_set(name, tree, inputs, slices, exif, seed, given_formats(spec))
            done[name] = {
                'files': len(manifest['files']),
                'sources': [s['name'] for s in manifest['sources']],
            }
    return done


def print_row(row: dict[str, Any]) -> None:
    """One line per verdict: the bar, the verdict, the counts and the interval (never an id or a name)."""
    where = f' [{row["project"]}]' if 'project' in row else ''
    if row['verdict'] == 'not_measured':
        print(f'{row["bar"]}: not measured ({row["reason"]})')
    else:
        rate = 'n/a' if row['rate'] is None else f'{row["rate"]:.4f}'
        print(
            f'{row["bar"]}{where}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, rate {rate}, '
            f'lower95 {row["lower95"]:.4f}, upper95 {row["upper95"]:.4f})'
        )


def run_rows(args: argparse.Namespace, api_for: Callable[[str], Any] | None = None) -> int:
    print(json.dumps(registered()))
    chosen = list(ROWS) if 'all' in args.row else args.row
    judged = json.loads(args.judge_verdicts.read_text()) if args.judge_verdicts else None
    verdicts: list[dict[str, Any]] = []

    def connect(project: str) -> Any:
        if api_for:
            return api_for(project)
        return HttpApi(args.api, project, headers=api_auth.headers_for(args.api, args))

    edited_api = connect(args.edited_project) if args.edited_project else None
    immich = (
        ImmichConfig(args.immich_url, args.immich_key_file, args.immich_landing)
        if args.import_kind == 'immich'
        else None
    )
    for project in args.project:
        api = connect(project)
        run = Run(
            api, project, sets.WorkTree(args.work), args.ingest_root or str(args.work),
            args.timeout, args.folder_source, judged, args.import_kind, edited_api, args.edited_project,
            immich,
        )  # fmt: skip
        for name in chosen:
            bars = bars_by_name(name)
            verdicts += ROW_FUNCS[name](run, bars)
    for row in verdicts:
        print_row(row)
    code = exit_code(verdicts)
    if code == 0 and any(r['verdict'] == 'not_measured' for r in verdicts):
        code = EXIT_PRECONDITION
    return code


def fetch_inputs(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Run one fetcher and merge its answer into ``<work>/_fetch/inputs.json`` (the ``--inputs`` file)."""
    if args.fetch in ('regions', 'formats') and not args.data_root:
        parser.error(f'--fetch {args.fetch} needs --data-root')
    if args.fetch == 'text' and not (args.textocr and args.oi_images_csv):
        parser.error('--fetch text needs --textocr and --oi-images-csv')
    tree = sets.WorkTree(args.work / FETCH_FOLDER)
    with fetcher.make_client() as client:
        fet = fetcher.Fetcher(tree, client)
        fragment = fetcher.run_fetch(args.fetch, fet, args)
    target = tree.under('inputs.json')
    target.parent.mkdir(parents=True, exist_ok=True)
    spec = json.loads(target.read_text()) if target.is_file() else {}
    spec[args.fetch] = fragment
    target.write_text(json.dumps(spec, indent=1, sort_keys=True))
    print(json.dumps({args.fetch: {'bytes_downloaded': fet.spent, 'inputs': str(target)}}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--prepare', action='store_true', help='make the public test sets in --work'
    )
    parser.add_argument(
        '--fetch',
        choices=FETCH_KINDS,
        help='download one public input kind into --work/_fetch and add it to --work/_fetch/inputs.json',
    )
    parser.add_argument('--textocr', type=Path, help='TextOCR annotations JSON (--fetch text)')
    parser.add_argument(
        '--oi-images-csv', type=Path, help='the Open Images train image list (--fetch text)'
    )
    parser.add_argument('--bars', action='store_true', help='print every registered bar and stop')
    parser.add_argument(
        '--cosines',
        type=Path,
        help='a JSON file of {class: [cosines]} for one encoder; prints the edited-copy cut',
    )
    parser.add_argument('--work', type=Path)
    parser.add_argument(
        '--set', action='append', choices=[*PREPARED, *FROM_INPUTS, 'all'], default=None
    )
    parser.add_argument(
        '--inputs',
        type=Path,
        help='JSON of fetched public files for the faces, regions and text sets',
    )
    parser.add_argument(
        '--detections', type=Path, help='recorded face-route answers for the faces selector'
    )
    parser.add_argument(
        '--detect-live',
        help='API base url: run the faces selector candidates through POST /faces/detect',
    )
    parser.add_argument(
        '--data-root', type=Path, help='the folder that holds the public sets (--prepare)'
    )
    parser.add_argument('--seed', type=int, default=sets.DEFAULT_SEED)
    parser.add_argument('--row', action='append', choices=[*ROWS, 'all'], default=None)
    parser.add_argument(
        '--project', action='append', default=[], help='repeat: one library per encoder'
    )
    parser.add_argument(
        '--edited-project',
        default='',
        help='the library whose edited_copy stacks the cleanup row checks are never merged (default: --project)',
    )
    parser.add_argument('--api', default=DEFAULT_API)
    api_auth.add_api_key_argument(parser)
    parser.add_argument(
        '--ingest-root', help='where the API reads --work from (default: --work itself)'
    )
    parser.add_argument(
        '--folder-source',
        default='',
        help='the name of the folder source the folders row makes (default: completeness-folders)',
    )
    parser.add_argument('--import-kind', choices=['takeout', 'immich'], default='takeout')
    parser.add_argument('--immich-url', help='the Immich address of --import-kind immich')
    parser.add_argument(
        '--immich-key-file',
        type=Path,
        help="a file holding that Immich's API key (read by path, never printed)",
    )
    parser.add_argument(
        '--immich-landing', type=Path, help='the folder the import downloads Immich originals into'
    )
    parser.add_argument(
        '--judge-verdicts', type=Path, help='the vision judge answer for the colour row'
    )
    parser.add_argument('--timeout', type=float, default=DEFAULT_TIMEOUT)
    return parser


def main(argv: Sequence[str] | None = None, api_for: Callable[[str], Any] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bars:
        print(json.dumps(registered()))
        return 0
    if args.cosines:
        classes = json.loads(args.cosines.read_text())
        print(
            json.dumps(
                {
                    'edited_copy_cut': library_rows.suggest_cut(classes),
                    'classes': {k: len(v) for k, v in classes.items()},
                }
            )
        )
        return 0
    if not args.work:
        parser.error('--work is required')
    if args.fetch:
        return fetch_inputs(args, parser)
    if args.prepare:
        if not args.data_root:
            parser.error('--prepare needs --data-root')
        chosen = args.set or ['all']
        wanted = [*PREPARED, *FROM_INPUTS] if 'all' in chosen else list(chosen)
        done = prepare(sets.WorkTree(args.work), Inputs(args.data_root), wanted, args)
        print(json.dumps(done, indent=1))
        return 0
    if not args.project or not args.row:
        parser.error('scoring needs --project (repeatable) and --row')
    if args.import_kind == 'immich' and not (
        args.immich_url and args.immich_key_file and args.immich_landing
    ):
        parser.error(
            '--import-kind immich needs --immich-url, --immich-key-file and --immich-landing'
        )
    return run_rows(args, api_for)


if __name__ == '__main__':
    raise SystemExit(main())
