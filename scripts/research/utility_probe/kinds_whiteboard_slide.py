"""Run RQ8: the data of the ``whiteboard`` and ``slide`` kinds on the shared utility probe (``fit.py``, run RQ10).

``fit.py`` holds the method (probe, cut rule, arms, intervals); this module holds only what is particular to the
two kinds: the kinds' registration, the rows built from the Open Images pin and the judges' verdicts, the
numbers-only LPM frames, and the stop rule of the card. It is also the command line for the whole run, because
``fit.py`` registers only the screenshot kind: every command not listed here is handed to ``fit.py`` after the
kinds are registered.

    # 1. the photos the judges decide (one word each: whiteboard | slide | contains | neither)
    kinds_whiteboard_slide.py candidates --out candidates.json
    # 2. one rows file per kind from the pin and the settled verdicts {open images id: word}
    kinds_whiteboard_slide.py rows --kind whiteboard --verdicts v.json --out rows_whiteboard.json [--lpm-dir D]
    kinds_whiteboard_slide.py rows --kind slide      --verdicts v.json --out rows_slide.json
    # 3. the shared commands, unchanged (vectors are cached per row id and shared with run RQ10)
    kinds_whiteboard_slide.py dry-run --rows rows_slide.json --kind slide
    kinds_whiteboard_slide.py vectors --rows rows_slide.json --out-dir D --device cuda:0
    kinds_whiteboard_slide.py phrases --kind slide --out-dir D --device cuda:0
    kinds_whiteboard_slide.py fit --rows rows_slide.json --vectors-dir D --kind slide --out-dir D2

Data roots come from ``UTILITY_PROBE_DATA`` (the folder of the fetched sets) or the path arguments. The note is
``docs/research/whiteboard_slide_eval.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.utility_probe import fit


if TYPE_CHECKING:
    from collections.abc import Sequence


KIND_NAMES = ('whiteboard', 'slide')
OI_LABELS = {'Whiteboard', 'Presentation'}
VERDICTS = ('whiteboard', 'slide', 'contains', 'neither')
MIN_JUDGED_POSITIVES = 100
"""The card's stop rule: fewer judged positives per kind and the held-out half would be too small."""
MIN_TRAIN_POSITIVES = MIN_JUDGED_POSITIVES // 2
"""The shared script's floor is 300 (the screenshot card); this card's is half of its stop rule."""
EXIT_STOP = 3
LPM_SUFFIXES = {'.jpg', '.jpeg', '.png'}
JUDGE_QUESTION = 'Is this photo itself a whiteboard or a slide?'
JUDGE_PROMPT = (
    f'{JUDGE_QUESTION} Answer with one word. whiteboard: the photo is of a whiteboard (the board is the subject). '
    'slide: the photo is of a presentation slide or a screen showing one. contains: a board, slide or screen is '
    'somewhere in the picture (a classroom, an office, a meeting room) but the photo is of something else. '
    'neither: no board or slide at all.'
)


def register_kinds() -> None:
    """Both kinds on the shared script; the card names no extra phrases and no sub-kinds."""
    for name in KIND_NAMES:
        fit.register(fit.KindSpec(name, name, added_phrases=(), subkinds=()))


register_kinds()


# ------------------------------------------------------------------ the rows


def _load(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def candidates(oi_pin: Path, oi_dir: Path) -> list[dict[str, Any]]:
    """The Open Images photos the judges decide: those carrying ``Whiteboard`` or ``Presentation``."""
    return [
        {'id': p['image_id'], 'path': str(oi_dir / f'{p["image_id"]}.jpg'), 'labels': p['labels']}
        for p in _load(oi_pin)['photos']
        if OI_LABELS & set(p['labels'])
    ]


def _check_verdicts(verdicts: dict[str, str], known: set[str]) -> None:
    for stem, word in verdicts.items():
        if word not in VERDICTS:
            raise ValueError(f'{stem}: verdict {word!r} is not one of {VERDICTS}')
        if stem not in known:
            raise ValueError(
                f'{stem}: not a candidate (no Whiteboard or Presentation label in the pin)'
            )


def assemble(
    kind: str,
    *,
    oi_pin: Path,
    oi_dir: Path,
    verdicts: Path,
    coco_dir: Path,
    coco_n: int,
    seed: int,
    lpm_dir: Path | None = None,
) -> list[fit.Row]:
    """The rows of one kind (section 1.3 of the note).

    Only judged photos enter. A photo judged ``kind`` is a positive; ``contains`` is a hard negative ("a photo
    with one in it") and ``neither`` an ordinary negative; a photo judged the other kind is left out. LPM frames
    (``slide`` only) are numbers-only positives. The COCO sample is the one run RQ10 draws (same seed, same ids).
    """
    if kind not in KIND_NAMES:
        raise ValueError(f'{kind!r} is not one of {KIND_NAMES}')
    verdict = _load(verdicts)
    _check_verdicts(verdict, {c['id'] for c in candidates(oi_pin, oi_dir)})
    rows: list[fit.Row] = []
    for p in _load(oi_pin)['photos']:
        stem = p['image_id']
        word = verdict.get(stem)
        if word is None or (word in KIND_NAMES and word != kind):
            continue
        role = {kind: 'positive', 'contains': 'hard_negative', 'neither': 'judged_ordinary'}[word]
        rows.append(
            fit.Row(
                f'oi:{stem}', str(oi_dir / f'{stem}.jpg'), 'openimages', role,
                frozenset({kind}) if word == kind else frozenset(),
            )
        )  # fmt: skip
    if kind == 'slide' and lpm_dir is not None:
        rows += [
            fit.Row(
                f'lpm:{q.name}', str(q), 'lpm', 'positive', frozenset({'slide'}), 'numbers_only'
            )
            for q in sorted(Path(lpm_dir).iterdir())
            if q.suffix.lower() in LPM_SUFFIXES
        ]
    names = sorted(q.name for q in Path(coco_dir).iterdir())
    for name in random.Random(seed).sample(names, min(coco_n, len(names))):
        rows.append(
            fit.Row(f'coco:{name}', str(Path(coco_dir) / name), 'coco', 'ordinary', frozenset())
        )
    return sorted(rows, key=lambda r: r.id)


def check_judged_positives(
    rows: Sequence[fit.Row], kind: str, minimum: int = MIN_JUDGED_POSITIVES
) -> int:
    """The card's stop rule: judged positives only (a numbers-only frame is not one)."""
    n = sum(1 for r in rows if kind in r.positive_for and r.restriction == 'fit')
    if n < minimum:
        raise fit.TooFewPositivesError(
            f'{kind}: {n} judged positives, fewer than {minimum}; stop and report'
        )
    return n


# ------------------------------------------------------------------ the shared fit with this card's floor

_SHARED_RUN_KIND = fit.run_kind


def run_kind_with_card_floor(
    rows: Sequence[fit.Row],
    kind: str,
    vectors: Any,
    phrases: Any,
    **kwargs: Any,
) -> fit.KindResult:
    """``fit.run_kind`` with the floor of this card (``fit.py fit`` has no option for it)."""
    kwargs.setdefault('min_positives', MIN_TRAIN_POSITIVES)
    return _SHARED_RUN_KIND(rows, kind, vectors, phrases, **kwargs)


# ------------------------------------------------------------------ command line


def _own_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest='command', required=True)

    def paths(p: argparse.ArgumentParser) -> None:
        p.add_argument('--oi-pin', type=Path)
        p.add_argument('--oi-dir', type=Path)

    p = sub.add_parser('candidates', help='the photos to judge, with the question, as JSON')
    paths(p)
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(func=_cmd_candidates)

    p = sub.add_parser('rows', help='the rows file of one kind from the pin and the verdicts')
    paths(p)
    p.add_argument('--kind', choices=KIND_NAMES, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--verdicts', type=Path, required=True, help='JSON {open images id: word}')
    p.add_argument('--coco-dir', type=Path)
    p.add_argument('--coco-n', type=int, default=3000)
    p.add_argument('--lpm-dir', type=Path, help='LPM slide frames (numbers only), slide kind')
    p.add_argument('--seed', type=int, default=fit.SEED)
    p.set_defaults(func=_cmd_rows)
    return ap


def _path(args: argparse.Namespace, key: str) -> Path:
    return getattr(args, key) or fit._default_path(key)


def _cmd_candidates(args: argparse.Namespace) -> int:
    found = candidates(_path(args, 'oi_pin'), _path(args, 'oi_dir'))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({'question': JUDGE_QUESTION, 'prompt': JUDGE_PROMPT, 'photos': found}, indent=1)
    )
    sys.stdout.write(f'{len(found)} candidates -> {args.out}\n')
    return 0


def _cmd_rows(args: argparse.Namespace) -> int:
    rows = assemble(
        args.kind,
        oi_pin=_path(args, 'oi_pin'),
        oi_dir=_path(args, 'oi_dir'),
        verdicts=args.verdicts,
        coco_dir=_path(args, 'coco_dir'),
        coco_n=args.coco_n,
        seed=args.seed,
        lpm_dir=args.lpm_dir,
    )
    fit.write_rows(args.out, rows)
    sys.stdout.write(json.dumps(fit.count_rows(rows, args.kind, args.seed), indent=1) + '\n')
    try:
        check_judged_positives(rows, args.kind)
    except fit.TooFewPositivesError as err:
        sys.stderr.write(f'STOP: {err}\n')
        return EXIT_STOP
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ('candidates', 'rows'):
        parsed = _own_parser().parse_args(args)
        return int(parsed.func(parsed))
    fit.run_kind = run_kind_with_card_floor
    return fit.main(args)


if __name__ == '__main__':
    raise SystemExit(main())
