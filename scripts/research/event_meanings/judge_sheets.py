"""Run RQ7: contact sheets of the event groups for the judges, and the merge of their verdicts into the truth.

    judge_sheets.py sheets --groups G --root R --out DIR --key KEY.json [--kind K ...] [--per-kind N]
    judge_sheets.py merge --groups G --key KEY.json --judge-a A.json ... --judge-b B.json ... \
        [--settled S.json] --out event_truth.json

``sheets`` writes one JPEG per group (up to 12 photos in a 4-column grid, numbered, no file name) under
``DIR/sheets/`` and ``DIR/requests.jsonl`` (one row per sheet: sheet id, image, prompt). Sheet ids are hashes, so
the sheets and requests name neither the group nor its uploader. The judges get ``DIR`` only: ``KEY.json``
(sheet id to group id) is written to a separate path and stays with the coordinator, who also starts the judges
(the pattern of ``scripts/research/judge_run.py``). A judge answers one JSON list, one object per sheet:
``{"sheet": id, "is_kind": "yes" | "no" | "unsure", "named_kind": <kind name> | "other"}``.

``merge`` takes two judges' files: both yes confirms a group, both no rejects it (the kind they agree on is
recorded as a candidate for that kind, never used as a positive), anything else is ``unsettled`` until the
coordinator's ``--settled`` file ({sheet id: "yes" | "no"}) decides it. The prompt names the kind asked about:
a blind question cannot ask "is this a party" without saying "party", the limit the note records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.event_meanings import vectors as ev


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SCHEMA = 'event-truth/1'
SALT = 'rq7-judge-sheets'
TILE = 256
COLUMNS = 4
ANSWERS = ('yes', 'no', 'unsure')
KINDS: dict[str, str] = {
    'beach_day': 'a day at a beach, lake shore or pool side: people on sand or by water for leisure',
    'birthday': 'a birthday celebration: a cake, candles, gifts, a family or children gathered for it',
    'camping': 'a camping trip: tents, caravans, camp fires or a camp site',
    'christmas': 'Christmas: a Christmas market, tree, lights, decorations or a Christmas gathering',
    'concert': 'a concert: a stage with musicians or a singer and an audience',
    'dinner': 'a dinner or banquet: people seated at a table with a meal',
    'festival': 'a festival: a fair, folk or music festival with crowds, stalls or stages',
    'fireworks': 'fireworks: bursts of light in a night sky',
    'graduation': 'a graduation ceremony: gowns, caps, diplomas, a hall or a campus',
    'hiking': 'a hike: people walking on trails in hills, forests or mountains',
    'parade': 'a parade: a procession of people, floats or bands along a street',
    'party': 'a party: people celebrating together, music, drinks or decorations indoors or out',
    'picnic': 'a picnic: people eating outdoors on a blanket, in a park or on a meadow',
    'sightseeing': 'sightseeing: tourists visiting landmarks, old towns or museums',
    'sports_match': 'a sports match: players on a pitch or court and spectators',
    'swimming': 'swimming: people swimming in a pool, lake or sea',
    'wedding': 'a wedding: a bride and groom, a ceremony or a wedding party',
    'winter_sport': 'winter sports: skiing, snowboarding, sledding or skating on snow or ice',
}


class MissingVerdictError(ValueError):
    """A judge left a sheet unanswered; a merge never guesses."""


def sheet_id(group_id: str) -> str:
    """The opaque id of a group's sheet (salted hash; it names neither the group nor its kind)."""
    return 's' + hashlib.sha256(f'{SALT}|{group_id}'.encode()).hexdigest()[:12]


def prompt(sheet: str, kind: str, n_photos: int) -> str:
    names = ', '.join(sorted(KINDS))
    return (
        f'This image is a contact sheet of {n_photos} photos, numbered 1 to {n_photos}. They were taken by one '
        'photographer on one day. Question: do they show one event of this kind: '
        f'"{kind}" ({KINDS[kind]})? Judge only what is visible; answer "unsure" when you cannot tell. '
        f'Then name the kind of event that fits best, from this list: {names}, or "other". '
        'Reply with only this JSON object and nothing else: '
        f'{{"sheet": "{sheet}", "is_kind": "yes" | "no" | "unsure", "named_kind": "<kind name or other>"}}'
    )


def render_sheet(paths: Sequence[Path], dest: Path) -> None:
    rows = -(-len(paths) // COLUMNS)
    canvas = Image.new('RGB', (TILE * COLUMNS, TILE * rows), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for n, p in enumerate(paths):
        with Image.open(p) as opened:
            tile = opened.convert('RGB')
        tile.thumbnail((TILE - 4, TILE - 4))
        x, y = (n % COLUMNS) * TILE, (n // COLUMNS) * TILE
        canvas.paste(tile, (x + 2, y + 2))
        draw.rectangle((x + 2, y + 2, x + 24, y + 18), fill=(0, 0, 0))
        draw.text((x + 6, y + 4), str(n + 1), fill=(255, 255, 255))
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, 'JPEG', quality=85)


def write_sheets(
    groups: Sequence[ev.Group], root: Path, out: Path, key_path: Path
) -> dict[str, str]:
    """One sheet and one request per group; the key (sheet id to group id) goes to ``key_path`` alone."""
    key: dict[str, str] = {}
    requests = []
    for g in groups:
        sid = sheet_id(g.id)
        key[sid] = g.id
        render_sheet([root / f for f in g.files], out / 'sheets' / f'{sid}.jpg')
        requests.append(
            {
                'sheet': sid,
                'image': f'sheets/{sid}.jpg',
                'prompt': prompt(sid, g.kind, len(g.files)),
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / 'requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in requests))
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, indent=1, sort_keys=True))
    return key


def _by_sheet(verdicts: Sequence[Mapping[str, Any]], label: str) -> dict[str, Mapping[str, Any]]:
    out = {v['sheet']: v for v in verdicts}
    for v in out.values():
        if v['is_kind'] not in ANSWERS:
            raise ValueError(
                f'{label}: {v["sheet"]}: is_kind {v["is_kind"]!r} is not one of {ANSWERS}'
            )
    return out


def merge(
    key: Mapping[str, str],
    kinds: Mapping[str, str],
    judge_a: Sequence[Mapping[str, Any]],
    judge_b: Sequence[Mapping[str, Any]],
    settled: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """Group id -> ``{kind, status, named_kind}`` from two judges and the coordinator's settlements."""
    a, b = _by_sheet(judge_a, 'judge A'), _by_sheet(judge_b, 'judge B')
    absent = sorted(s for s in key if s not in a or s not in b)
    if absent:
        raise MissingVerdictError(f'{len(absent)} sheets lack a verdict, e.g. {absent[:3]}')
    truth: dict[str, dict[str, Any]] = {}
    for sid, gid in key.items():
        va, vb = a[sid]['is_kind'], b[sid]['is_kind']
        named = (
            a[sid]['named_kind'] if a[sid].get('named_kind') == b[sid].get('named_kind') else None
        )
        named = named if named in KINDS else None
        if sid in settled:
            if settled[sid] not in ('yes', 'no'):
                raise ValueError(f'{sid}: a settlement is "yes" or "no", not {settled[sid]!r}')
            status = 'confirmed' if settled[sid] == 'yes' else 'rejected'
        elif va == vb == 'yes':
            status = 'confirmed'
        elif va == vb == 'no':
            status = 'rejected'
        else:
            status = 'unsettled'
        truth[gid] = {
            'kind': kinds[gid],
            'status': status,
            'named_kind': named if status == 'rejected' else None,
        }
    return truth


def summarise(
    truth: Mapping[str, Mapping[str, Any]],
    key: Mapping[str, str],
    judge_a: Sequence[Mapping[str, Any]],
    judge_b: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    a, b = _by_sheet(judge_a, 'judge A'), _by_sheet(judge_b, 'judge B')
    counts: dict[str, dict[str, int]] = {}
    candidates: dict[str, list[str]] = {}
    for gid, v in truth.items():
        per_kind = counts.setdefault(v['kind'], {'confirmed': 0, 'rejected': 0, 'unsettled': 0})
        per_kind[v['status']] += 1
        if v['status'] == 'rejected' and v['named_kind']:
            candidates.setdefault(v['named_kind'], []).append(gid)
    agree = sum(a[s]['is_kind'] == b[s]['is_kind'] for s in key)
    return {
        'by_kind': dict(sorted(counts.items())),
        'candidates_for_other_kinds': {k: sorted(v) for k, v in sorted(candidates.items())},
        'judges_agree': {'k': agree, 'n': len(key)},
    }


def _read_verdicts(paths: Sequence[Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in paths:
        doc = json.loads(p.read_text())
        out += doc['verdicts'] if isinstance(doc, dict) else doc
    return out


def _cmd_sheets(args: argparse.Namespace) -> int:
    groups = ev.read_groups(args.groups)
    if args.kind:
        groups = [g for g in groups if g.kind in args.kind]
    if args.per_kind:
        seen: dict[str, int] = {}
        kept = []
        for g in groups:
            seen[g.kind] = seen.get(g.kind, 0) + 1
            if seen[g.kind] <= args.per_kind:
                kept.append(g)
        groups = kept
    root = ev.data_root(args.root)
    write_sheets(groups, root, args.out, args.key)
    sys.stdout.write(f'{len(groups)} sheets in {args.out / "sheets"}; key at {args.key}\n')
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    groups = ev.read_groups(args.groups)
    key = json.loads(args.key.read_text())
    a, b = _read_verdicts(args.judge_a), _read_verdicts(args.judge_b)
    settled = json.loads(args.settled.read_text()) if args.settled else {}
    truth = merge(key, {g.id: g.kind for g in groups}, a, b, settled)
    doc = {'schema': SCHEMA, 'groups': truth, 'summary': summarise(truth, key, a, b)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1))
    sys.stdout.write(json.dumps(doc['summary'], indent=1) + '\n')
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('sheets', help='write the contact sheets, the requests and the private key')
    s.add_argument('--groups', type=Path, required=True)
    s.add_argument('--root', type=Path, help='photos folder (default: $EVENT_MEANINGS_DATA)')
    s.add_argument('--out', type=Path, required=True, help='what the judges are given')
    s.add_argument(
        '--key', type=Path, required=True, help='sheet id -> group id; keep it away from the judges'
    )
    s.add_argument('--kind', action='append', help='only these kinds (repeatable)')
    s.add_argument('--per-kind', type=int, help='at most this many groups per kind')
    s.set_defaults(func=_cmd_sheets)
    m = sub.add_parser('merge', help='merge two judges and the settlements into the truth file')
    m.add_argument('--groups', type=Path, required=True)
    m.add_argument('--key', type=Path, required=True)
    m.add_argument('--judge-a', type=Path, nargs='+', required=True)
    m.add_argument('--judge-b', type=Path, nargs='+', required=True)
    m.add_argument('--settled', type=Path)
    m.add_argument('--out', type=Path, required=True)
    m.set_defaults(func=_cmd_merge)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    sys.exit(main())
