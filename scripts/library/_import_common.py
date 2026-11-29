"""What every library import script shares: ingesting files through the product, sending batches, the report.

An import script runs outside the product (the formats it reads change). It never writes to the library
itself: each file goes in through ``POST /ingest/image`` (the product's own route; a file the library holds
answers ``duplicate`` with the same id, so a second run ingests nothing twice), then what the source knows
about the photo goes to ``POST {L}/imports/{kind}/batch``, 500 items at a time. Albums are sent before the
photos that name them.

The calls use :class:`scripts.bench._eval_api.HttpApi`: a timeout on every call, a wait-and-retry on the
engine's ``503 Retry-After``, and a raised error on any other failed status (httpx timeouts,
https://www.python-httpx.org/advanced/timeouts/).
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import httpx


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from pathlib import Path

    from scripts.bench._eval_api import Api

BATCH_MAX = 500
"""The most items one batch route call takes (``MAX_IMPORT_ITEMS`` of the wire)."""
EXIT_FAILED = 1
EXIT_BAD_OPTION = 2
EXIT_PRECONDITION = 3
"""The exit codes of every import script: something failed (the report says what), a bad option, a missing
precondition."""
INGEST_FAILURES_SHOWN = 10
REFUSALS_SHOWN = 20


@dataclass
class Report:
    """The counts and the lists a person reads after a run; written as JSON with ``--report``."""

    counts: dict[str, int] = field(default_factory=dict)
    lists: dict[str, list[str]] = field(default_factory=dict)

    def count(self, name: str, n: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + n

    def note(self, name: str, line: str) -> None:
        self.lists.setdefault(name, []).append(line)

    def render(self, shown: int = REFUSALS_SHOWN) -> str:
        lines = [f'{name}: {n}' for name, n in sorted(self.counts.items())]
        for name, found in sorted(self.lists.items()):
            lines.append(f'{name} ({len(found)}):')
            lines += [f'  {line}' for line in found[:shown]]
            if len(found) > shown:
                lines.append(f'  ... {len(found) - shown} more (see the report file)')
        return '\n'.join(lines)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1, sort_keys=True), encoding='utf-8')


def chunks[T](items: Sequence[T], size: int = BATCH_MAX) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def ingest_file(api: Api, path: str, source: str) -> tuple[str | None, str | None]:
    """Put one file in through the product: ``(image_id, None)``, or ``(None, reason)``.

    A ``duplicate`` that names a stored photo counts as stored (a copy of one the library holds)."""
    try:
        body = api.post('/ingest/image', {'path': path, 'source': source})
    except httpx.HTTPStatusError as exc:
        return None, f'HTTP {exc.response.status_code}'
    except httpx.TransportError as exc:
        return None, f'{type(exc).__name__}: {exc}'
    status = body.get('status')
    if status in ('success', 'duplicate') and body.get('image_id'):
        return str(body['image_id']), None
    return None, f'status {status}'


def send_batches(api: Api, kind: str, items: Iterable[dict[str, Any]], report: Report) -> bool:
    """Send ``items`` in batches of at most :data:`BATCH_MAX`; fold each answer into ``report``.

    ``False`` when a batch call failed (the rest is not sent: the run says where it stopped, and running
    it again resumes, because what is in stays in)."""
    everything = list(items)
    for batch in chunks(everything):
        try:
            answer = api.post(f'/library/imports/{kind}/batch', {'items': list(batch)})
        except (httpx.HTTPStatusError, httpx.TransportError) as exc:
            report.note('batches failed', f'{type(exc).__name__}: {exc}')
            return False
        report.count('sent', len(batch))
        for name, key in (
            ('written', 'written'),
            ('already up to date', 'unchanged'),
            ('kept your change', 'kept_person_change'),
            ('refused', 'refused'),
            ('times with no time zone', 'no_zone'),
        ):
            report.count(name, int(answer.get(key, 0)))
        for line in answer.get('refusals', []):
            report.note('refused by the library', line)
    return True


def fail(message: str, code: int = EXIT_PRECONDITION) -> int:
    print(message, file=sys.stderr)
    return code
