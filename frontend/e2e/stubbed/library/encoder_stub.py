"""The library's search model routes (`GET /library/encoder`, `POST /library/encoder/re_embed`) as the
contract serves them: the wire example with the state, sentence and progress of each state."""

from __future__ import annotations

from typing import Any

from fixtures.wire import library_model


SENTENCES = {
    'ready': 'The library and this install use the same search model.',
    'switch_needed': (
        "This library's photos were embedded with PE-Core L/14-336; this install serves "
        'MobileCLIP2-S2. Search, things, memories and stacks need a re-embed: 12,400 photos '
        'and 51,000 objects, no re-ingest.'
    ),
    're_embedding': 'Photos are being embedded with MobileCLIP2-S2. Search works again when it is done.',
    'failed': 'The last re-embed stopped before it finished. Start it again; finished photos are kept.',
}


def encoder_status(state: str, done: int = 0, total: int = 12_400) -> dict[str, Any]:
    """One served status; `progress` is set only while re-embedding."""
    return library_model(
        'LibraryEncoder',
        state=state,
        reason=SENTENCES[state],
        progress={'done': done, 'total': total} if state == 're_embedding' else None,
        job_ids=['job-1'] if state == 're_embedding' else [],
    )


class EncoderStub:
    """What is served now; while re-embedding, each read moves on: 5,000 photos done, then ready."""

    def __init__(self, state: str) -> None:
        self.state = state
        self.done = 0
        self.starts: list[str | None] = []

    def read(self, _request: Any, _match: Any) -> Any:
        if self.state == 're_embedding':
            if self.done == 0:
                self.done = 5_000
            else:
                self.state = 'ready'
        return encoder_status(self.state, done=self.done)

    def start(self, request: Any, _match: Any) -> Any:
        self.starts.append(request.headers.get('idempotency-key'))
        self.state, self.done = 're_embedding', 0
        return (202, encoder_status(self.state))


def serve_encoder(stub: Any, state: str = 'ready') -> EncoderStub:
    served = EncoderStub(state)
    stub.on('GET', r'/library/encoder$', served.read)
    stub.on('POST', r'/library/encoder/re_embed$', served.start)
    return served
