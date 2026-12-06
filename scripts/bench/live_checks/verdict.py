"""The verdict logic and parsers of the live checks: pure functions, no network, no database.

Every row ends as a ``Row``: a name, a verdict (``pass``, ``fail``, ``info`` or ``skip``), the bar it was
held to, a one-line summary and a data dict. ``Row.json_line`` is the machine form the runner prints.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal

from scripts.bench.library_bench_budgets import percentile


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

Verdict = Literal['pass', 'fail', 'info', 'skip']

#: The card genuinely cannot decode the stream (4:2:2, ProRes, ...): a recorded, acceptable fallback.
ACCEPTED_FALLBACKS: Final = frozenset({'codec_not_decodable'})
_UTILITY: Final = re.compile(r'^\s*(select|insert|update|delete|with)\b', re.IGNORECASE)
_PLACEHOLDER: Final = re.compile(r'\$(\d+)')
_HEX: Final = re.compile(r'[0-9a-f]{7,40}')


@dataclass
class Row:
    name: str
    verdict: Verdict
    bar: str
    summary: str
    data: dict[str, Any] = field(default_factory=dict)

    def json_line(self) -> str:
        return json.dumps(
            {
                'row': self.name,
                'verdict': self.verdict,
                'bar': self.bar,
                'summary': self.summary,
                'data': self.data,
            },
            sort_keys=True,
            default=str,
        )


def worst(verdicts: Iterable[Verdict]) -> Verdict:
    """``fail`` beats ``info`` beats ``pass``; ``skip`` only when every part skipped."""
    seen = set(verdicts)
    if 'fail' in seen:
        return 'fail'
    if 'info' in seen:
        return 'info'
    return 'pass' if 'pass' in seen else 'skip'


# --- db_top -------------------------------------------------------------------------------------


def explainable(query: str) -> bool:
    """A statement ``EXPLAIN`` can take: a DML or ``SELECT`` that is not a scope bind."""
    if not _UTILITY.match(query):
        return False
    return 'op_bind_scope(' not in query and 'set_config' not in query


def placeholder_count(query: str) -> int:
    """The highest ``$n`` of a normalised ``pg_stat_statements`` text (0: none)."""
    return max((int(n) for n in _PLACEHOLDER.findall(query)), default=0)


def plan_findings(
    plan: Mapping[str, Any],
    relation_rows: Mapping[str, int],
    *,
    seq_min_rows: int,
    loops_max: int,
) -> list[str]:
    """What is wrong in one ``EXPLAIN (FORMAT JSON)`` plan root: a sequential scan of a relation above
    ``seq_min_rows`` rows, a nested loop whose inner side ran more than ``loops_max`` times (actual loops of
    an analyzed plan; the outer side's estimated rows of a generic plan, which carries no actuals)."""
    found: list[str] = []
    node_type = plan.get('Node Type')
    if node_type == 'Seq Scan':
        relation = plan.get('Relation Name', '?')
        rows = relation_rows.get(relation, 0)
        if rows > seq_min_rows:
            found.append(f'seq scan of {relation} ({rows} rows)')
    children = plan.get('Plans', [])
    if node_type == 'Nested Loop' and len(children) == 2:
        outer, inner = children
        loops = int(inner.get('Actual Loops', 0)) or int(outer.get('Plan Rows', 0))
        if loops > loops_max:
            found.append(f'nested loop with {loops} loops')
    for child in children:
        found.extend(
            plan_findings(child, relation_rows, seq_min_rows=seq_min_rows, loops_max=loops_max)
        )
    return found


def db_top_verdict(findings: Mapping[str, Sequence[str]], n_statements: int) -> tuple[Verdict, str]:
    """``fail`` when any explained top statement has a finding; ``info`` when no statement could be read."""
    if n_statements == 0:
        return 'info', 'pg_stat_statements holds no statement in this window'
    flagged = {q: f for q, f in findings.items() if f}
    if flagged:
        return 'fail', f'{len(flagged)} of the top statements have a seq scan or a big nested loop'
    return 'pass', f'{n_statements} top statements read, none with a seq scan or a big nested loop'


def since_reset_verdict(verdict: Verdict, summary: str, stats_reset: object) -> tuple[Verdict, str]:
    """``--since-reset`` needs a reset: with none recorded the window is the whole server uptime, so the
    row cannot be read as a soak window and is at most ``info``."""
    if stats_reset is None:
        return (
            'info' if verdict == 'pass' else verdict
        ), f'{summary}; no reset recorded, window unknown'
    return verdict, f'{summary}; window since {stats_reset}'


# --- vchord_live --------------------------------------------------------------------------------


def latency_summary(ms: Sequence[float]) -> dict[str, float]:
    return {'p50_ms': percentile(ms, 0.5), 'p95_ms': percentile(ms, 0.95), 'n': float(len(ms))}


def recall_at_k(approx: Sequence[int], exact: Sequence[int]) -> float:
    """The share of the exact top-k the approximate answer holds (1.0 for an empty exact list)."""
    if not exact:
        return 1.0
    return len(set(approx) & set(exact)) / len(set(exact))


def mean_recall(pairs: Iterable[tuple[Sequence[int], Sequence[int]]]) -> float | None:
    values = [recall_at_k(a, e) for a, e in pairs]
    return sum(values) / len(values) if values else None


def parse_captions(text: str) -> list[str]:
    """Captions from a COCO ``captions_*.json`` (``annotations[].caption``) or one per line."""
    stripped = text.lstrip()
    if stripped.startswith('{'):
        body = json.loads(text)
        found = [str(a['caption']).strip() for a in body.get('annotations', []) if 'caption' in a]
    else:
        found = [line.strip() for line in text.splitlines()]
    return [c for c in dict.fromkeys(found) if c]


def pick_queries(captions: Sequence[str], n: int, seed: int) -> list[str]:
    """``n`` captions, the same ones for the same seed (a stable order of the sorted set)."""
    import random

    ordered = sorted(captions)
    return random.Random(seed).sample(ordered, min(n, len(ordered)))


def index_verdict(
    *, has_index: bool, valid: bool, ready: bool, table_rows: int, min_rows: int
) -> tuple[Verdict, str]:
    """One vector table: an index above ``min_rows`` rows must exist and be valid and ready."""
    if has_index and not (valid and ready):
        return 'fail', 'index is invalid or not ready'
    if not has_index:
        if table_rows >= min_rows:
            return 'fail', f'no vchordrq index on {table_rows} rows'
        return 'info', f'no index (table below {min_rows} rows reads exactly)'
    return 'pass', 'index valid'


def search_verdict(
    p95_ms: float | None, recall: float | None, *, p95_bar_ms: float, recall_bar: float
) -> tuple[Verdict, str]:
    if p95_ms is None and recall is None:
        return 'skip', 'no search ran'
    bad = []
    if p95_ms is not None and p95_ms > p95_bar_ms:
        bad.append(f'p95 {p95_ms:.0f} ms over {p95_bar_ms:.0f} ms')
    if recall is not None and recall < recall_bar:
        bad.append(f'recall {recall:.3f} under {recall_bar:.2f}')
    return ('fail', '; '.join(bad)) if bad else ('pass', 'p95 and recall within their bars')


# --- gpu_video ----------------------------------------------------------------------------------

_MEDIA_KEYS: Final = ('encoder', 'decoder', 'encoder_fallback', 'decoder_fallback')


def media_fields(
    result: Mapping[str, Any] | None, progress: Mapping[str, Any] | None
) -> dict[str, Any]:
    """The ``gpu_media.record`` fields of a job, from its result, else its progress counters."""
    for source in (result, progress):
        if source and any(source.get(k) is not None for k in _MEDIA_KEYS):
            return {k: source.get(k) for k in _MEDIA_KEYS}
    return {}


def gpu_tally(jobs: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts of the recorded decoder and encoder and of each fallback reason, and the violations: a CPU
    run with no recorded reason, or with a reason that is not one the card genuinely forces."""
    counts: dict[str, int] = {}
    violations: list[str] = []
    n_with = 0
    for job in jobs:
        fields = media_fields(job.get('result'), job.get('progress'))
        if not fields:
            continue
        n_with += 1
        for side in ('decoder', 'encoder'):
            ran = fields.get(side)
            if ran is None:
                continue
            counts[f'{side}_{ran}'] = counts.get(f'{side}_{ran}', 0) + 1
            if ran != 'cpu':
                continue
            reason = fields.get(f'{side}_fallback')
            counts[f'{side}_fallback_{reason}'] = counts.get(f'{side}_fallback_{reason}', 0) + 1
            if reason is None:
                violations.append(f'{job.get("id")}: {side} on cpu with no recorded reason')
            elif reason not in ACCEPTED_FALLBACKS:
                violations.append(f'{job.get("id")}: {side} fell back ({reason})')
    return {'jobs_with_media_fields': n_with, 'counts': counts, 'violations': violations}


def gpu_verdict(tally: Mapping[str, Any]) -> tuple[Verdict, str]:
    if tally['violations']:
        return (
            'fail',
            f'{len(tally["violations"])} fallbacks the card should not need or without a reason',
        )
    if tally['jobs_with_media_fields'] == 0:
        return 'info', 'no recent video job carries decoder/encoder fields'
    return (
        'pass',
        f'{tally["jobs_with_media_fields"]} jobs, every CPU fallback has an accepted reason',
    )


def parse_dmon(text: str) -> list[dict[str, int]]:
    """Rows of ``nvidia-smi dmon -s u`` (``gpu sm mem enc dec jpg ofa``); header lines and ``-`` cells skipped."""
    rows: list[dict[str, int]] = []
    columns: list[str] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == '#':
            if 'gpu' in parts:
                columns = list(parts[1:])
            continue
        if not columns or len(parts) < len(columns):
            continue
        row = {}
        for name, cell in zip(columns, parts, strict=False):
            if cell.lstrip('-').isdigit():
                row[name] = int(cell)
        if 'gpu' in row:
            rows.append(row)
    return rows


def check_gpus(gpus: str) -> str:
    """A comma list of GPU indexes that leaves out GPU 1 (never used by this project's checks)."""
    if not re.fullmatch(r'\d(,\d)*', gpus) or '1' in gpus.split(','):
        msg = f'--gpus must be a comma list of GPU indexes without 1, got {gpus!r}'
        raise ValueError(msg)
    return gpus


def peak_utilisation(samples: Sequence[Mapping[str, int]]) -> dict[int, dict[str, int]]:
    """The highest ``enc`` and ``dec`` percent seen per GPU."""
    peaks: dict[int, dict[str, int]] = {}
    for sample in samples:
        gpu = sample['gpu']
        slot = peaks.setdefault(gpu, {'enc': 0, 'dec': 0})
        for key in ('enc', 'dec'):
            slot[key] = max(slot[key], sample.get(key, 0))
    return peaks


# --- dup_start ----------------------------------------------------------------------------------


def dup_verdict(
    *,
    first_status: int,
    other_key_status: int | None,
    other_key_error: str | None,
    same_key_status: int | None,
    same_key_job: str | None,
    first_job: str | None,
    served_state_running: bool | None,
) -> tuple[Verdict, str]:
    """A start, a start with another key, a start with the same key, and the served running state."""
    if first_status != 202 or first_job is None:
        return 'info', f'the job did not start on the empty project (status {first_status})'
    problems = []
    if other_key_status != 409 or other_key_error != 'job_busy':
        problems.append(
            f'other key answered {other_key_status} {other_key_error}, wanted 409 job_busy'
        )
    if same_key_status != 202 or same_key_job != first_job:
        problems.append(
            f'same key answered {same_key_status} job {same_key_job}, wanted the first job'
        )
    if served_state_running is not True:
        problems.append('the served state does not say running/queued')
    return (
        ('fail', '; '.join(problems))
        if problems
        else ('pass', 'busy, idempotent and served as running')
    )


# --- about --------------------------------------------------------------------------------------


def tag_matches(tag: str, release_version: str, commit: str | None) -> bool:
    """The image tag (``repo:0.7.0``, ``repo:v0.7.0-1a2b3c4``) names the served release or commit."""
    label = tag.rsplit(':', 1)[-1].lower().lstrip('v')
    if label == release_version.lower().lstrip('v'):
        return True
    if release_version.lower().lstrip('v') in label.split('-'):
        return True
    if not commit:
        return False
    return any(
        _HEX.fullmatch(p) and (commit.startswith(p[:7]) or p.startswith(commit))
        for p in label.split('-')
    )


def about_verdict(
    about: Mapping[str, Any] | None,
    license_status: int,
    notices_status: int,
    image_tag: str | None,
) -> tuple[Verdict, str]:
    if about is None:
        return 'fail', 'GET /about did not answer JSON'
    problems = []
    if license_status != 200:
        problems.append(f'/about/license answered {license_status}')
    if notices_status != 200:
        problems.append(f'/about/notices answered {notices_status}')
    if not about.get('release_version'):
        problems.append('no release_version')
    if not about.get('build_date'):
        problems.append('no build_date')
    release = about.get('release_version')
    if image_tag and release and not tag_matches(image_tag, str(release), about.get('commit')):
        problems.append(f'served release {release} does not match tag {image_tag}')
    if problems:
        return 'fail', '; '.join(problems)
    return ('pass' if image_tag else 'info'), (
        'about answers and matches the image tag'
        if image_tag
        else 'about answers (no --image-tag to match)'
    )
