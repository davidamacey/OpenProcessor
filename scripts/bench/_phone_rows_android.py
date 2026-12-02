"""Row ``compare --platform android`` of the chapter 17 gate (lane EK17): the server against the Android backup.

The asset list is the one ``phone/android/scripts/gate_backup.sh`` (lane AND2) exports after its run on the emulator
(or the test device). It is the iOS list of chapter 16 (``{"assets": [{ref, role, file | image_id, sha256, favourite,
albums}]}``, read by ``_phone_rows_device.assets_of``) with Android's differences:

* A motion photo is one file with the clip inside (chapter 9 reads it), an edit made by another app is another
  file the server stacks (chapter 9's pass): there are no member roles, so an asset may carry ``motion`` (true) and
  ``edited_of`` (the ``ref`` of the original it was made from).
* A top level ``run`` object holds what the script read from the device: ``kills`` (``adb shell am kill`` count),
  ``upload_paused_seconds``, ``second_run_bytes`` (bytes the second backup uploaded), ``periodic_runs`` (the
  WorkManager periodic work) and ``user_initiated_runs`` (the user-initiated data transfer job), the last two from
  ``adb shell dumpsys jobscheduler``; and ``media_access`` (``full`` or ``selected``: the app's permission state, the
  least-privilege photo permission the person gave). ``media_access`` is recorded, never judged.

The server's holdings are the same checks as iOS (every original kept once, favourites and albums equal) through
``row_compare``; the member-role check does not apply to Android and is recorded as such.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from scripts.bench._phone_kit import Kit, new_phone, not_measured, recorded, score
from scripts.bench._phone_rows_device import assets_of, row_compare
from scripts.bench._phone_rows_hdr import feed_rows
from scripts.bench._phone_rows_upload import file_facts


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from scripts.bench._eval_api import Bar

MIN_KILLS: Final = 3
MIN_PAUSE_SECONDS: Final = 60
MEMBERS_BAR: Final = 'compare_members_wrong'
LIVE: Final = 'live'


def run_facts(path: Path) -> dict[str, Any]:
    """The ``run`` object of the exported list (empty when the script wrote none)."""
    return dict(json.loads(path.read_text()).get('run') or {})


def motion_not_motion(
    assets: Sequence[Mapping[str, Any]], served: Mapping[str, Mapping[str, Any]]
) -> tuple[int, int]:
    """Exported motion photos the server does not serve as ``live`` (a missing photo counts): (wrong, checked)."""
    motion = [a for a in assets if a.get('motion')]
    wrong = sum(1 for a in motion if served.get(a['image_id'], {}).get('media') != LIVE)
    return wrong, len(motion)


def edited_not_stacked(
    assets: Sequence[Mapping[str, Any]], served: Mapping[str, Mapping[str, Any]]
) -> tuple[int, int]:
    """Edits whose stack on the server is not the stack of the original they were made from: (wrong, checked)."""
    by_ref = {a['ref']: a for a in assets}
    edits = [a for a in assets if a.get('edited_of')]
    wrong = 0
    for edit in edits:
        original = by_ref.get(edit['edited_of'])
        mine = served.get(edit['image_id'], {}).get('stack_id')
        theirs = served.get(original['image_id'], {}).get('stack_id') if original else None
        wrong += int(mine is None or mine != theirs)
    return wrong, len(edits)


def jobs_missing(run: Mapping[str, Any]) -> tuple[int, int]:
    """The periodic work and the user-initiated job each ran at least once: (missing, 2)."""
    missing = sum(
        1 for key in ('periodic_runs', 'user_initiated_runs') if int(run.get(key) or 0) < 1
    )
    return missing, 2


def survived_short(run: Mapping[str, Any]) -> tuple[int, int]:
    """The run was hard enough: 3 kills and a 60 s pause of the upload service (each missing counts): (short, 2)."""
    short = int(int(run.get('kills') or 0) < MIN_KILLS)
    short += int(int(run.get('upload_paused_seconds') or 0) < MIN_PAUSE_SECONDS)
    return short, 2


def row_compare_android(kit: Kit, bars: Mapping[str, Bar]) -> list[dict[str, Any]]:
    """The common checks of ``compare``, then Android's: motion, stacking, the kills, the jobs, the second run."""
    assets_file = kit.option('assets')
    if not assets_file or not kit.option('device'):
        return [
            not_measured(
                bars,
                'compare_originals_not_kept',
                'needs --assets (the list gate_backup.sh of the Android app exports) and --device',
            )
        ]
    common = [v for v in row_compare(kit, bars) if v['bar'] != MEMBERS_BAR]
    assets = [a for a in assets_of(Path(assets_file)) if a['role'] == 'original']
    run = run_facts(Path(assets_file))
    _, device = new_phone(kit.http, 'EK17 scripted phone (android compare)')
    served = feed_rows(kit.http, device)
    for a in assets:
        a['image_id'] = a.get('image_id') or _image_id(a)
    return [
        *common,
        recorded(
            MEMBERS_BAR,
            not_applicable='Android has no member roles (chapter 9 reads motion and edits)',
        ),
        score(bars, 'compare_android_motion_not_live', *motion_not_motion(assets, served)),
        score(bars, 'compare_android_edits_not_stacked', *edited_not_stacked(assets, served)),
        score(bars, 'compare_android_jobs_not_run', *jobs_missing(run)),
        score(bars, 'compare_android_run_too_gentle', *survived_short(run)),
        score(
            bars,
            'compare_android_second_run_bytes',
            int(int(run.get('second_run_bytes') or 0) > 0),
            1,
        ),
        recorded('compare_android_media_access', media_access=run.get('media_access')),
    ]


def _image_id(asset: Mapping[str, Any]) -> str:
    return str(file_facts(Path(asset['file']))['image_id'])
