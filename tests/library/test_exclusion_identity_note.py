"""The identity note of a person rule: read from the person's best faces, never fails open on a rule that
is not a person rule or a face model with no entry."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from src.db.repos import exclusion_review as review, exclusion_sweep as sweep_repo
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.domain.exclusion_identity import LOW_IDENTITY_NOTE, IdentityRule
from src.services.library import exclusion_identity as svc
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest


PROJECT = uuid.UUID(int=3)
RULE = uuid.UUID(int=4)
PERSON = review.PersonRule(rule_key=1, rule_id=RULE, person_key=50)
CENTRE = np.eye(8, dtype=np.float32)[0]


def _world(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cosine: float,
    model: str = 'a_model',
    person: review.PersonRule | None = PERSON,
) -> None:
    async def space(_target: Any) -> Any:
        return SimpleNamespace(model_key=model)

    async def person_rule(*_a: Any) -> Any:
        return person

    async def seeds(*_a: Any, **_k: Any) -> list[int]:
        return [1, 2, 3]

    async def vectors(_s: Any, _p: Any, keys: list[int]) -> dict[int, np.ndarray]:
        v = np.zeros(8, np.float32)
        v[0], v[1] = cosine, np.sqrt(1 - cosine**2)
        return dict.fromkeys(keys, v)

    monkeypatch.setattr(svc, 'embedding_space', space)
    monkeypatch.setattr(review, 'person_rule', person_rule)
    monkeypatch.setattr(sweep_repo, 'seed_faces', seeds)
    monkeypatch.setattr(svc, 'face_vectors', vectors)
    monkeypatch.setattr(
        svc, 'identity_rule_for', lambda m: IdentityRule(CENTRE, 0.10) if m == 'a_model' else None
    )


def _note() -> str | None:
    return asyncio.run(svc.identity_note(fake_session(), PROJECT, RULE))


def test_a_person_of_masked_looking_faces_is_named_in_the_rules_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _world(monkeypatch, cosine=0.3)
    assert _note() == LOW_IDENTITY_NOTE


def test_a_person_of_clean_faces_has_no_note(monkeypatch: pytest.MonkeyPatch) -> None:
    _world(monkeypatch, cosine=0.01)
    assert _note() is None


def test_a_rule_that_names_no_person_has_no_note(monkeypatch: pytest.MonkeyPatch) -> None:
    _world(monkeypatch, cosine=0.3, person=None)
    assert _note() is None


def test_a_face_model_with_no_entry_has_no_note(monkeypatch: pytest.MonkeyPatch) -> None:
    _world(monkeypatch, cosine=0.3, model='another_model')
    assert _note() is None


def test_a_library_with_no_face_space_has_no_note(monkeypatch: pytest.MonkeyPatch) -> None:
    _world(monkeypatch, cosine=0.3)

    async def none(_target: Any) -> Any:
        raise EmbeddingSpaceError('embedding_space_not_found', 'no face space')

    monkeypatch.setattr(svc, 'embedding_space', none)
    assert _note() is None
