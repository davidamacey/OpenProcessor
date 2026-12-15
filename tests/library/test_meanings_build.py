"""The meanings build without a database: the scoring of a batch, the difference of the edges, the "off"
state and the start rules. The rows it writes and the lock are in ``test_meanings_build_db.py``."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from src.db.repos.meaning_writes import plan_edges
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.domain.meanings import PhotoFacts, resolve_limits
from src.domain.search_floor import phrase_floor
from src.schemas.curation.meaning_set import MeaningSetBody
from src.services.library.meanings import build, document, entities, phrases, status
from tests._fake_args import fake_resolved_space, fake_session, fake_uuid


if TYPE_CHECKING:
    from src.services.embedding_spaces.text_towers import TextEncoding


MODEL = 'pe_core_l14_336@1'


def _entry(name: str, phrase: str, **more: Any) -> dict[str, Any]:
    return {
        'name': name,
        'kind': 'theme',
        'labels': {'en': name.title()},
        'phrases': [phrase, f'{phrase} again'],
        **more,
    }


def _body(*entries: dict[str, Any]) -> MeaningSetBody:
    return MeaningSetBody.model_validate({'meanings': list(entries)})


def _axis(i: int, dim: int = 4) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[i] = 1.0
    return v


def _phrase_vectors(body: MeaningSetBody) -> dict[str, np.ndarray]:
    """``beach`` phrases lie on axis 0, ``snow`` on axis 1, the contrast phrases on axis 2."""
    axis = {'beach': 0, 'snow': 1, 'pets': 3}
    out: dict[str, np.ndarray] = {}
    for m in body.meanings:
        for t in m.phrases:
            out[t] = _axis(axis[m.name])
        for t in m.contrast_phrases:
            out[t] = _axis(2)
    return out


def _scored(body: MeaningSetBody, threshold: float = 0.5) -> list[build.ScoredMeaning]:
    limits = {m.name: resolve_limits((threshold, None), floor=None) for m in body.meanings}
    keys = {m.name: 100 + i for i, m in enumerate(body.meanings)}
    return build.scored_meanings(body, limits, _phrase_vectors(body), keys)


def _photos(*rows: list[float]) -> tuple[list[int], np.ndarray]:
    return [10 + i for i in range(len(rows))], np.asarray(rows, dtype=np.float32)


def test_the_right_photos_match_each_meaning_with_their_best_cosine() -> None:
    body = _body(_entry('beach', 'a beach'), _entry('snow', 'a snowy field'))
    keys, matrix = _photos([1, 0, 0, 0], [0, 1, 0, 0], [0.6, 0.8, 0, 0], [0, 0, 1, 0])
    wanted = build.match_batch(keys, matrix, _scored(body), None)
    assert wanted == {
        (100, 10): pytest.approx(1.0),
        (101, 11): pytest.approx(1.0),
        (101, 12): pytest.approx(0.8),
        # the third photo is 0.6 to the beach: above 0.5, so it is a beach match too
        (100, 12): pytest.approx(0.6),
    }


def test_a_photo_nearer_the_contrast_phrase_does_not_match() -> None:
    body = _body(_entry('beach', 'a beach', contrast_phrases=['a pool']))
    keys, matrix = _photos([1, 0, 0, 0], [0.8, 0, 0.9, 0])
    assert set(build.match_batch(keys, matrix, _scored(body), None)) == {(100, 10)}


def test_a_required_class_is_a_guard_and_a_photo_without_one_does_not_match() -> None:
    body = _body(_entry('pets', 'a pet', require_classes=['cat', 'dog']))
    keys, matrix = _photos([0, 0, 0, 1], [0, 0, 0, 1])
    facts = {
        10: PhotoFacts(frozenset({'dog'}), True, 0.0, False),
        11: PhotoFacts(frozenset({'car'}), True, 0.0, False),
    }
    assert set(build.match_batch(keys, matrix, _scored(body), facts)) == {(100, 10)}


def test_a_meaning_with_a_keep_out_limit_keeps_out_the_photos_between_it_and_its_threshold() -> (
    None
):
    body = _body(_entry('beach', 'a beach'), _entry('snow', 'a snowy field'))
    limits = {
        'beach': resolve_limits((0.5, None), floor=None, keep_out=0.3),
        'snow': resolve_limits((0.5, None), floor=None),
    }
    scored = build.scored_meanings(body, limits, _phrase_vectors(body), {'beach': 100, 'snow': 101})
    keys, matrix = _photos(
        [1, 0, 0, 0], [0.4, 0.9165, 0, 0], [0.2, 0.98, 0, 0], [0, 0.4, 0, 0.9165]
    )
    wanted = build.match_batch(keys, matrix, scored, None)
    assert set(wanted) == {(100, 10), (101, 11), (101, 12)}
    # photo 11 is 0.4 to the beach: kept out, not listed; photo 13 is 0.4 to the snow, which has no limit
    assert build.keep_out_batch(keys, matrix, scored, wanted) == {
        (100, 11): pytest.approx(0.4, abs=1e-4)
    }


def _screenshot_world() -> tuple[list[build.ScoredMeaning], list[int], np.ndarray, dict]:
    """One utility meaning, keep-out 0.3 with a text gate of 0.01; four photos, each 0.4 to it."""
    body = _body(_entry('beach', 'a beach', kind='utility'))
    limits = {
        'beach': resolve_limits((0.5, None), floor=None, keep_out=0.3, keep_out_text_min=0.01)
    }
    scored = build.scored_meanings(body, limits, _phrase_vectors(body), {'beach': 100})
    keys, matrix = _photos(*[[0.4, 0.9165, 0, 0]] * 4)
    return scored, keys, matrix, build.match_batch(keys, matrix, scored, None)


def _facts(area: float, *, read: bool) -> PhotoFacts:
    return PhotoFacts(frozenset(), True, area, False, text_read=read)


def test_the_text_gate_frees_a_photo_whose_text_was_read_and_is_short_of_it() -> None:
    scored, keys, matrix, wanted = _screenshot_world()
    facts = {
        10: _facts(0.02, read=True),
        11: _facts(0.01, read=True),
        12: _facts(0.0099, read=True),
        13: _facts(0.0, read=True),
    }
    assert set(build.keep_out_batch(keys, matrix, scored, wanted, facts)) == {(100, 10), (100, 11)}


def test_a_photo_with_no_text_read_falls_back_to_the_plain_band() -> None:
    scored, keys, matrix, wanted = _screenshot_world()
    unread = {k: _facts(0.0, read=False) for k in keys}
    assert set(build.keep_out_batch(keys, matrix, scored, wanted, unread)) == {
        (100, k) for k in keys
    }
    assert set(build.keep_out_batch(keys, matrix, scored, wanted)) == {(100, k) for k in keys}


def test_a_gated_band_asks_for_the_text_area_and_the_text_read_and_an_ungated_one_does_not() -> (
    None
):
    scored, *_ = _screenshot_world()
    needs = build.guard_needs(scored)
    assert (needs.text_area, needs.text_read, needs.any) == (True, True, True)
    plain = build.scored_meanings(
        _body(_entry('beach', 'a beach', kind='utility')),
        {'beach': resolve_limits((0.5, None), floor=None, keep_out=0.3)},
        {'a beach': _axis(0), 'a beach again': _axis(0)},
        {'beach': 100},
    )
    assert not build.guard_needs(plain).any


def test_a_meaning_with_no_limit_is_not_scored() -> None:
    body = _body(_entry('beach', 'a beach'), _entry('snow', 'a snowy field'))
    limits = {'beach': resolve_limits((0.5, None), floor=None), 'snow': None}
    scored = build.scored_meanings(body, limits, _phrase_vectors(body), {'beach': 100, 'snow': 101})
    assert [s.name for s in scored] == ['beach']


def test_a_meaning_with_no_threshold_of_its_own_is_scored_at_the_phrase_floor_and_listed_not_measured() -> (
    None
):
    body = _body(_entry('beach', 'a beach'))
    limits = document.limits_for(body, MODEL)
    own = limits['beach']
    assert own is not None
    assert own.source == 'phrase_floor'
    assert own.photo == phrase_floor(MODEL)
    assert document.n_not_measured(body, MODEL) == 1
    scored = build.scored_meanings(body, limits, _phrase_vectors(body), {'beach': 100})
    keys, matrix = _photos([0.2, 0.98, 0, 0], [0.1, 0.995, 0, 0])
    assert set(build.match_batch(keys, matrix, scored, None)) == {(100, 10)}


def test_a_model_with_neither_a_threshold_nor_a_floor_scores_no_meaning() -> None:
    body = _body(_entry('beach', 'a beach'))
    limits = document.limits_for(body, 'unknown_encoder@1')
    assert limits == {'beach': None}
    assert build.scored_meanings(body, limits, _phrase_vectors(body), {'beach': 100}) == []


def test_the_guard_needs_are_what_the_scored_meanings_name() -> None:
    body = _body(
        _entry('beach', 'a beach'),
        _entry('snow', 'a snowy field', forbid_classes=['person'], data_guards=['no_faces']),
        _entry('pets', 'a pet', require_classes=['cat']),
    )
    needs = build.guard_needs(_scored(body))
    assert needs.class_names == ['cat', 'person']
    assert needs.faces
    assert not needs.camera_make
    assert not needs.text_area
    assert needs.any
    assert not build.guard_needs(_scored(_body(_entry('beach', 'a beach')))).any


# --- the difference of the edges (statement B4) -----------------------------------------------------

OLD, NEW = 7, 8


def test_nothing_changes_when_the_stored_edges_are_the_matches() -> None:
    existing = {(100, 10): [(OLD, 0.75)], (101, 11): [(OLD, 0.5)]}
    plan = plan_edges(existing, {(100, 10): 0.75, (101, 11): 0.5}, NEW)
    assert plan.delete == []
    assert plan.upsert == []
    assert plan.changed == set()


def test_an_edit_of_one_meaning_rewrites_only_its_rows_although_the_analyser_moved() -> None:
    """The analyser is in the edge's key and a new document revision is a new analyser: the rows of a
    meaning nobody edited stay under the old one and are not written."""
    existing = {(100, 10): [(OLD, 0.75)], (101, 10): [(OLD, 0.5)], (101, 11): [(OLD, 0.5)]}
    wanted = {(100, 10): 0.75, (101, 10): 0.5}  # snow lost photo 11
    plan = plan_edges(existing, wanted, NEW)
    assert plan.delete == [(101, 11, OLD)]
    assert plan.upsert == []
    assert plan.changed == {(101, 11)}


def test_a_new_match_is_one_upsert_and_a_changed_score_replaces_the_row() -> None:
    existing = {(100, 10): [(OLD, 0.75)]}
    plan = plan_edges(existing, {(100, 10): 0.5, (100, 12): 0.9}, NEW)
    assert plan.delete == [(100, 10, OLD)]
    assert plan.upsert == [(100, 10, 0.5), (100, 12, pytest.approx(0.9))]
    assert plan.changed == {(100, 10), (100, 12)}


def test_a_score_that_changed_under_the_current_analyser_is_updated_not_deleted() -> None:
    plan = plan_edges({(100, 10): [(NEW, 0.75)]}, {(100, 10): 0.5}, NEW)
    assert plan.delete == []
    assert plan.upsert == [(100, 10, 0.5)]


def test_a_score_is_compared_as_the_real_column_stores_it() -> None:
    stored = float(np.float32(0.3))
    assert plan_edges({(100, 10): [(OLD, stored)]}, {(100, 10): 0.3}, NEW).upsert == []


def test_a_second_row_of_a_pair_is_dropped() -> None:
    plan = plan_edges({(100, 10): [(OLD, 0.5), (6, 0.5)]}, {(100, 10): 0.5}, NEW)
    assert plan.delete == [(100, 10, 6)]
    assert plan.upsert == []


# --- off: nothing is written ------------------------------------------------------------------------


def _current(model: str | None, *, limits: dict[str, Any], loaded: bool = True) -> status.Current:
    body = _body(_entry('beach', 'a beach'))
    return status.Current(document.LoadedSet(body, 3) if loaded else None, model, limits, 'en')


def test_with_no_limit_for_the_model_nothing_is_created_and_the_run_says_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def current(_project: Any) -> status.Current:
        return _current('unknown_encoder@1', limits={'beach': None})

    async def forbidden(*_a: Any, **_k: Any) -> None:
        raise AssertionError('an off run must not write')

    monkeypatch.setattr(build, '_current', current)
    monkeypatch.setattr(entities, 'sync', forbidden)
    monkeypatch.setattr(build.template, 'install', forbidden)
    assert asyncio.run(build.start_run(fake_uuid(SimpleNamespace()))) == 'off'


def test_a_library_with_no_document_gets_the_shipped_set_when_it_can_be_scored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed: list[bool] = []
    states = [_current(MODEL, limits={}, loaded=False), _current(MODEL, limits={'beach': object()})]

    async def current(_project: Any) -> status.Current:
        return states.pop(0)

    async def install() -> bool:
        installed.append(True)
        return True

    async def space() -> str:
        return 'space'

    monkeypatch.setattr(build, '_current', current)
    monkeypatch.setattr(build.template, 'install', install)
    monkeypatch.setattr(build, 'frame_space', space)
    got = asyncio.run(build.prepare(fake_uuid(SimpleNamespace())))
    assert installed == [True]
    assert not isinstance(got, str)


def test_a_library_with_no_document_and_a_model_the_set_cannot_score_stays_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def current(_project: Any) -> status.Current:
        return _current('unknown_encoder@1', limits={}, loaded=False)

    async def forbidden() -> None:
        raise AssertionError('nothing is stored while off')

    monkeypatch.setattr(build, '_current', current)
    monkeypatch.setattr(build.template, 'install', forbidden)
    assert asyncio.run(build.prepare(fake_uuid(SimpleNamespace()))) == 'off'


def test_a_text_model_this_deployment_cannot_encode_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def encoder(_space: Any):
        yield object()

    async def refuse(*_a: Any, **_k: Any) -> Any:
        raise EmbeddingSpaceError('embedding_model_unavailable', 'no text model', status=422)

    monkeypatch.setattr(phrases, 'text_encoder', encoder)
    monkeypatch.setattr(phrases, 'encode', refuse)
    cur = _current(MODEL, limits={'beach': object()})
    assert (
        asyncio.run(build._encode(cur, fake_resolved_space(SimpleNamespace())))
        == 'text_model_unavailable'
    )


def test_an_id_that_is_not_a_photo_id_is_refused_before_anything_is_read() -> None:
    from src.core.exceptions import RequestRejectedError

    with pytest.raises(RequestRejectedError) as raised:
        asyncio.run(build.start_build(fake_session(), fake_uuid(SimpleNamespace()), ['not-an-id']))
    assert raised.value.status_code == 422


# --- the phrases ------------------------------------------------------------------------------------


def test_every_phrase_is_encoded_once_even_when_two_meanings_share_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _body(_entry('beach', 'a beach'), _entry('snow', 'a beach'))
    asked: list[str] = []

    async def encode(_encoder: Any, text: str, _space: Any) -> Any:
        asked.append(text)
        return SimpleNamespace(literal=json.dumps([1.0, 0.0, 0.0, 0.0]))

    async def run() -> dict[str, np.ndarray]:
        monkeypatch.setattr(phrases, 'encode_query_text', lambda e, x, t, s: encode(e, t, s))
        return await phrases.encode(
            cast('TextEncoding', object()),
            phrases.phrases_of(body),
            fake_resolved_space(SimpleNamespace(dim=4)),
        )

    got = asyncio.run(run())
    assert sorted(asked) == ['a beach', 'a beach again']
    assert set(got) == {'a beach', 'a beach again'}


def test_a_phrase_vector_of_another_dimension_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    async def encode(*_a: Any) -> Any:
        return SimpleNamespace(literal=json.dumps([1.0, 0.0]))

    monkeypatch.setattr(phrases, 'encode_query_text', encode)
    with pytest.raises(phrases.PhraseShapeError):
        asyncio.run(
            phrases.encode(
                cast('TextEncoding', object()),
                ['a beach'],
                fake_resolved_space(SimpleNamespace(dim=4)),
            )
        )
