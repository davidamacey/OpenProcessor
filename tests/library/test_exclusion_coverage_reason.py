"""Coverage says why photos wait when face detection is off (audit I2).

With ``OP_FACES_ENABLED=false`` the ingest marks every new photo's ``face_detector`` row ``skipped``;
a person rule fails closed on it (the photos stay out of view) while the page counts them as waiting.
The answer carries a served sentence so the screen can say the wait does not end by itself.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.services.library import exclusions
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=7)


class _Result:
    def one(self) -> Any:
        return SimpleNamespace(n_reviewed=0, n_candidates=0)

    def mappings(self) -> _Result:
        return self

    def all(self) -> list[Any]:
        return []


class _Session:
    async def execute(self, *_a: Any, **_k: Any) -> _Result:
        return _Result()


def _stub(monkeypatch: pytest.MonkeyPatch, kind: str, *, faces: bool) -> None:
    @contextlib.asynccontextmanager
    async def tx(_s: object, _p: object) -> Any:
        yield

    async def one(*_a: Any) -> dict[str, Any]:
        return {'rule_key': 1, 'subject_kind': kind}

    async def answer(*_a: Any) -> list[Any]:
        return [SimpleNamespace(n_excluded=0, n_candidates=0, n_waiting=3)]

    monkeypatch.setattr(exclusions, 'project_tx', tx)
    monkeypatch.setattr(exclusions, '_one', one)
    monkeypatch.setattr(exclusions, '_answer', answer)
    monkeypatch.setattr(exclusions, 'faces_enabled', lambda: faces)

    async def no_note(*_a: Any) -> None:
        return None

    monkeypatch.setattr(exclusions, 'identity_note', no_note)


def _coverage() -> Any:
    return asyncio.run(
        exclusions.coverage(fake_session(_Session()), PROJECT, str(uuid.UUID(int=1)))
    )


def test_a_person_rule_with_faces_off_says_the_wait_does_not_end_by_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub(monkeypatch, 'person', faces=False)
    note = _coverage().waiting_note
    assert note is not None
    assert 'Face detection is off' in note


@pytest.mark.parametrize(('kind', 'faces'), [('person', True), ('class', False), ('text', False)])
def test_no_note_while_faces_are_on_or_the_rule_is_not_a_person_rule(
    monkeypatch: pytest.MonkeyPatch, kind: str, faces: bool
) -> None:
    _stub(monkeypatch, kind, faces=faces)
    assert _coverage().waiting_note is None
