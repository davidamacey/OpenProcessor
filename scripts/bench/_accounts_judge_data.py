"""Verdicts of the data rows: jobs, quota, locked (lane EK13). Pure; no network."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scripts.bench import _accounts_wire as wire
from scripts.bench._accounts_bars import BARS
from scripts.bench._accounts_judge import SHOWN, verdict


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

JOB_KINDS = ('bulk_ingest', 'vlm', 'training')
LOCKED_PHOTOS = 30
# The surfaces INTERFACE section 10 names; each is counted for the locked ids, none may hold one.
LOCKED_SURFACES = (
    'photo_lists', 'search', 'memories', 'places', 'map', 'people', 'timeline_counts', 'duplicates',
    'exports', 'zips', 'prints', 'send_to_project',
)  # fmt: skip


def judge_jobs(o: Mapping[str, Any]) -> dict[str, Any]:
    """``o['jobs']`` by kind: requester, actor, library and key revocation; ``removed`` and ``disabled`` error codes."""
    failed = []
    jobs = o.get('jobs') or {}
    for kind in JOB_KINDS:
        row = jobs.get(kind)
        if not row:
            failed.append(f'{kind}: no job ran')
            continue
        failed += [
            f'{kind}: {field} is not A'
            for field in ('requested_by_is_a', 'actor_is_a', 'library_is_a')
            if row.get(field) is not True
        ]
        if row.get('key_revoked_within_tick') is not True:
            failed.append(f'{kind}: the job key outlived its tick')
    if o.get('removed') != wire.NOT_A_MEMBER:
        failed.append('a queued job after member removal did not fail not_a_member')
    if o.get('disabled') != wire.USER_NOT_ACTIVE:
        failed.append('a queued job after disable did not fail user_not_active')
    measured = dict(o) | {
        'failed': failed,
        'hook': 'the member row is deleted as the owner role: no route removes a member',
    }
    return verdict(BARS['jobs'], measured, not failed, judged=bool(jobs))


def judge_quota(o: Mapping[str, Any]) -> dict[str, Any]:
    failed = []
    if (o.get('over_status'), o.get('over_error')) != (413, wire.QUOTA):
        failed.append('the passing upload is not 413 quota_exceeded')
    if o.get('kept_after_413') != 0:
        failed.append('bytes were kept of a refused upload')
    usage, quota = o.get('parallel_usage'), o.get('quota_bytes')
    if usage is None or quota is None or usage > quota:
        failed.append('20 parallel uploads passed the quota')
    if o.get('usage') is None or o.get('usage') != o.get('uploaded_sum'):
        failed.append('usage is not the sum of the uploaded sizes')
    if o.get('folder_counted') is not False:
        failed.append('a folder ingest was counted')
    if o.get('erase_lowered') is not True:
        failed.append('an erase did not lower usage')
    judged = bool(o) and o.get('folder_counted') is not None
    return verdict(BARS['quota'], dict(o) | {'failed': failed}, not failed, judged=judged)


def judge_locked(o: Mapping[str, Any]) -> dict[str, Any]:
    """``o``: ``leaks`` (surface -> locked ids found), the unlocked list, expiry and Lock answers, files, move out."""
    failed = []
    leaks = o.get('leaks') or {}
    for surface in LOCKED_SURFACES:
        if surface not in leaks:
            failed.append(f'{surface}: not walked')
        elif leaks[surface]:
            failed.append(f'{surface}: {len(leaks[surface])} locked photos shown')
    if o.get('unlocked_count') != o.get('locked_count'):
        failed.append('the unlocked list does not hold exactly the locked photos')
    for key, label in (('after_expiry', 'expiry'), ('after_lock', 'Lock')):
        if o.get(key) != (403, wire.LOCKED):
            failed.append(f'after {label}: not 403 locked_folder_locked')
    if o.get('file_status') != 404:
        failed.append('a locked file is not 404 to a session that is not unlocked')
    if o.get('moved_out_intact') is not True:
        failed.append('moving out lost albums or people')
    measured = dict(o) | {'failed': failed[:SHOWN], 'expiry_by': o.get('expiry_by', 'unknown')}
    return verdict(BARS['locked'], measured, not failed, judged=bool(leaks))


def locked_ids_in(texts: Mapping[str, str], ids: Sequence[str]) -> dict[str, list[str]]:
    """For each surface, the locked ids its answers hold (the answers are text; ids are public ids)."""
    return {surface: [i for i in ids if i in text] for surface, text in texts.items()}
