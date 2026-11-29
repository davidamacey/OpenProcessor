"""Stub data for the viewer's look-up ("What is this?"): the library setting that offers it, the
job a press starts and the answers it reads, shaped like the wire models of
`contracts/ts/libraryWire.ts` (`JobRefWire`, `LookUpAnswer`, `LibrarySettings.lookup_available`).
The sentences are the stub's stand-ins for what the server serves.

`serve_lookup(stub)` serves the viewer with chapter 9's reads (`viewer9_stub.serve_viewer9`) and the
look-up routes on top, and returns the `LookUp` a test reads and changes.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.wire import library_model
from viewer9_stub import Viewer9, serve_viewer9


MODEL = 'Sample Vision 12B'
CAVEAT = f'Answered by {MODEL} on this server. It may be wrong and is not saved.'
ANSWER = 'A red-billed gull standing on a stone harbour wall, with fishing boats behind it.'
SENTENCE_UNSURE = f'{MODEL} could not tell what this shows. It may be wrong and is not saved.'
SENTENCE_BUSY = 'The model is busy with other work. Try again in a moment.'
SENTENCE_NOT_HOST = (
    'This server asks a model on another machine, so no photo is sent to it. '
    'Use a model on this server to look things up.'
)


@dataclass
class LookUp:
    """What `serve_lookup` serves and what the screen asked."""

    viewer9: Viewer9
    # The outcome the job ends with: done, unsure, failed or unavailable.
    outcome: str = 'done'
    # How many reads answer `running` before the end.
    running_reads: int = 1
    # The sentence of a refused start (409), or None.
    start_refusal: str | None = None
    started: list[str] = field(default_factory=list)
    reads: dict[str, int] = field(default_factory=dict)

    def answer(
        self, state: str, answer: str | None, caveat: str, model: str | None
    ) -> dict[str, Any]:
        return library_model(
            'LookUpAnswer', state=state, answer=answer, caveat=caveat, model_label=model
        )

    def ended(self) -> dict[str, Any]:
        if self.outcome == 'unsure':
            return self.answer('done', None, SENTENCE_UNSURE, MODEL)
        if self.outcome == 'failed':
            return self.answer('failed', None, SENTENCE_BUSY, None)
        if self.outcome == 'unavailable':
            return self.answer('unavailable', None, SENTENCE_NOT_HOST, None)
        return self.answer('done', ANSWER, CAVEAT, MODEL)


def serve_lookup(stub: Any, *, available: bool = True) -> LookUp:
    """Serve the viewer and the look-up routes; the library offers the look-up when `available`."""
    v = serve_viewer9(stub)
    v.settings['lookup_available'] = available
    look = LookUp(v)

    def start(_request: Any, match: Any) -> Any:
        if look.start_refusal:
            return (409, {'detail': look.start_refusal})
        look.started.append(match.group(1))
        job_id = f'job-lookup-{len(look.started)}'
        look.reads[job_id] = 0
        return {
            'kind': 'library_lookup',
            'kind_label': 'Look-up',
            'id': job_id,
            'label': 'What is this?',
            'started_at': None,
        }

    def read(_request: Any, match: Any) -> Any:
        job_id = match.group(2)
        look.reads[job_id] += 1
        if look.reads[job_id] <= look.running_reads:
            return look.answer('running', None, CAVEAT, None)
        return look.ended()

    stub.on('POST', r'/library/photos/([^/]+)/lookup$', start)
    stub.on('GET', r'/library/photos/([^/]+)/lookup/(job-lookup-[0-9]+)$', read)
    return look
