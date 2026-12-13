"""The blur cause and the expression counts in assisted culling and the stack ranking, offline (mocked reads).

Database tests of the same paths are pending the wave run (``tests/library/test_culling.py``, ``tests/db/test_stack_plans.py``).
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.db.repos import library_culling as culling_repo, library_stacks as stacks_repo
from src.domain.blur_cause import FACES_SOFT_WORDS
from src.domain.culling import BLUR_LABEL, Thresholds
from src.domain.focus_grid import FocusGrid
from src.domain.focus_targets import FaceFacts
from src.schemas.curation.library_organise import LibrarySelection
from src.services.library import annotations as photo_acts, blur_causes, culling, stack_ranking


PROJECT = uuid.uuid4()
LIMITS = Thresholds(blur_max=60.0, exposure_max=0.25, duplicate_of_top=True)
FACE = (0.0, 0.0, 0.5, 0.5)


def _soft_face_grid() -> FocusGrid:
    cells = bytearray([200]) * 100
    for r in range(5):
        for c in range(5):
            cells[r * 10 + c] = 30
    return FocusGrid(10, 10, bytes(cells))


def _reads(monkeypatch: pytest.MonkeyPatch, *, faces: dict[int, list[FaceFacts]]) -> MagicMock:
    reads = MagicMock()
    reads.grids = AsyncMock(return_value={1: _soft_face_grid(), 2: _soft_face_grid()})
    reads.faces = AsyncMock(return_value=faces)
    reads.subjects = AsyncMock(return_value={})
    monkeypatch.setattr(blur_causes.repo, 'focus_grids_of', reads.grids)
    monkeypatch.setattr(blur_causes.focus_reads, 'focus_faces', reads.faces)
    monkeypatch.setattr(blur_causes.focus_reads, 'main_subjects', reads.subjects)
    return reads


@pytest.mark.asyncio
async def test_the_cause_of_a_page_reads_the_main_faces_in_three_batch_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    big = FaceFacts(10, FACE, 5.0, 200)
    stranger = FaceFacts(11, (0.9, 0.9, 1.0, 1.0), 400.0, 40)
    reads = _reads(monkeypatch, faces={1: [big, stranger]})
    found = await blur_causes.causes_of(MagicMock(), PROJECT, [1, 2, 3], 60.0, faces_shown=True)
    assert {k: c.sentence for k, c in found.items()} == {1: FACES_SOFT_WORDS}
    reads.grids.assert_awaited_once()
    reads.faces.assert_awaited_once()
    reads.subjects.assert_awaited_once()


@pytest.mark.asyncio
async def test_canary_with_faces_off_no_face_is_read_and_the_faces_decide_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _reads(monkeypatch, faces={1: [FaceFacts(10, FACE, 5.0, 200)]})
    found = await blur_causes.causes_of(MagicMock(), PROJECT, [1, 2], 60.0, faces_shown=False)
    reads.faces.assert_not_awaited()
    assert (
        found == {}
    )  # no subject either: nothing to judge, and the picture is not soft everywhere


@pytest.mark.asyncio
async def test_a_photo_with_no_grid_has_no_cause_and_reads_nothing_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _reads(monkeypatch, faces={})
    reads.grids.return_value = {}
    assert await blur_causes.causes_of(MagicMock(), PROJECT, [1], 60.0, faces_shown=True) == {}
    reads.faces.assert_not_awaited()
    reads.subjects.assert_not_awaited()


def test_the_main_faces_leave_out_the_small_and_the_unmeasured() -> None:
    faces = [
        FaceFacts(1, (0.0, 0.0, 0.5, 0.5), 1.0, 200),
        FaceFacts(2, (0.5, 0.5, 0.7, 0.7), 1.0, 100),
        FaceFacts(3, (0.8, 0.8, 0.9, 0.9), 1.0, 99),
        FaceFacts(4, (0.1, 0.1, 0.2, 0.2), None, None),
    ]
    assert blur_causes.main_faces(faces) == [(0.0, 0.0, 0.5, 0.5), (0.5, 0.5, 0.7, 0.7)]
    assert blur_causes.main_faces([]) == []


@pytest.mark.asyncio
async def test_the_blur_pass_puts_the_cause_in_the_words_of_the_blur_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = [culling_repo.Blurry(1, 5.0), culling_repo.Blurry(2, 6.0)]
    monkeypatch.setattr(culling.repo, 'blurry_page', AsyncMock(return_value=page))
    monkeypatch.setattr(
        culling.repo,
        'signals_of',
        AsyncMock(
            return_value={
                1: SimpleNamespace(sharpness=5.0, exposure=None),
                2: SimpleNamespace(sharpness=6.0, exposure=None),
            }
        ),
    )
    monkeypatch.setattr(culling.meaning_reads, 'utility_photo_keys', AsyncMock(return_value=set()))
    monkeypatch.setattr(culling, '_roles', AsyncMock(return_value={}))
    caused = AsyncMock(return_value={1: SimpleNamespace(sentence=FACES_SOFT_WORDS)})
    monkeypatch.setattr(culling.blur_causes, 'causes_of', caused)
    p = culling._Pass(MagicMock(), PROJECT, MagicMock(), [], {}, LIMITS, faces_shown=True)
    found, more = await culling._blur_pass(p, None, 10)
    assert more is None
    by_key = dict(found)
    (reason,) = by_key[1].reasons
    assert reason.label == BLUR_LABEL
    assert reason.sentence.endswith(FACES_SOFT_WORDS)
    assert by_key[1].suggest == 'reject'
    assert by_key[2].reasons[0].cause is None
    assert caused.await_args is not None
    assert caused.await_args.kwargs == {'faces_shown': True}


# --- the expression counts of the best pick -------------------------------------------------------


def _facts(key: int, closed: int | None, smiling: int | None = None) -> stacks_repo.MemberFacts:
    return stacks_repo.MemberFacts(
        key, 1_000, None, None, None, 50.0, None, closed, smiling, True, None
    )


def test_a_member_carries_the_counts_of_its_stored_facts() -> None:
    member = stack_ranking.member_of(_facts(1, 2, 1), set())
    assert (member.closed_faces, member.smiling_faces) == (2, 1)
    assert stack_ranking.member_of(_facts(2, None), set()).closed_faces is None


def test_the_open_eyed_member_is_the_top_by_default_and_not_when_the_weight_is_off() -> None:
    facts = {1: _facts(1, 1), 2: _facts(2, 0), 3: _facts(3, 0)}
    weights = {'eyes_open': 1.0, 'smiles': 0.0}
    tops = stack_ranking.top_of_each([(uuid.UUID(int=1), [1, 2, 3])], facts, set(), weights)
    assert tops[uuid.UUID(int=1)] == 2
    off = stack_ranking.top_of_each(
        [(uuid.UUID(int=1), [1, 2, 3])], facts, set(), {'eyes_open': 0.0}
    )
    assert off[uuid.UUID(int=1)] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('traits', [False, True])
async def test_the_counts_are_joined_only_when_the_caller_asks(traits: bool) -> None:
    session = MagicMock()
    session.execute = AsyncMock(return_value=MagicMock(mappings=list))
    await stacks_repo.member_facts(session, [1, 2], traits=traits)
    sql = str(session.execute.await_args.args[0])
    assert ('photo_face_traits' in sql) is traits
    assert ('ft.closed_faces' in sql) is traits


@pytest.mark.asyncio
async def test_canary_faces_off_with_traits_stored_reads_no_count_and_ranks_no_eyes_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counts are stored but expressions are not served: the ranking reads the facts without them."""
    facts = AsyncMock(return_value={})
    monkeypatch.setattr(stack_ranking.repo, 'member_facts', facts)
    monkeypatch.setattr(
        stack_ranking.repo,
        'groups_needing_a_top',
        AsyncMock(
            side_effect=[
                [
                    SimpleNamespace(
                        group_id=uuid.uuid4(), members=[1], member_count=1, lineage_id=uuid.uuid4()
                    )
                ],
                [],
            ]
        ),
    )
    monkeypatch.setattr(stack_ranking.repo, 'set_auto_tops', AsyncMock(return_value=0))
    monkeypatch.setattr(
        stack_ranking.meaning_reads, 'utility_photo_keys', AsyncMock(return_value=set())
    )
    monkeypatch.setattr(
        stack_ranking.culling_profile,
        'load',
        AsyncMock(
            return_value=SimpleNamespace(
                body=SimpleNamespace(weights=SimpleNamespace(model_dump=dict))
            )
        ),
    )
    served = AsyncMock(return_value=False)
    monkeypatch.setattr(stack_ranking.expressions_access, 'served', served)

    class _Scope:
        async def __aenter__(self) -> Any:
            return MagicMock()

        async def __aexit__(self, *_a: Any) -> None:
            return None

    await stack_ranking.rank_stacks(lambda: _Scope(), PROJECT, uuid.uuid4())
    served.assert_awaited()
    assert facts.await_args is not None
    assert facts.await_args.kwargs == {'traits': False}


# --- the accepted reasons of an apply --------------------------------------------------------------


def test_an_apply_records_the_accepted_reasons_in_the_operation_params() -> None:
    act = culling.cull_act({1: 'reject'}, [BLUR_LABEL])
    assert act.reasons == (BLUR_LABEL,)
    params = photo_acts._params(act, LibrarySelection(image_ids=['a']))
    assert params['reasons'] == [BLUR_LABEL]
    assert params['set'] == {'pick': 'reject'}


def test_an_act_with_no_reasons_records_none() -> None:
    params = photo_acts._params(
        photo_acts.annotate_of({'pick': 'pick'}), LibrarySelection(image_ids=['a'])
    )
    assert 'reasons' not in params


def test_the_pass_list_and_the_cursor_id_are_unchanged_without_an_eyes_pass() -> None:
    """The eyes reason was not built (QB frames and QD0 missed), so the passes and the cursor id keep their place."""
    assert [f.__name__ for f in culling._PASSES] == ['_utility_pass', '_blur_pass', '_stack_pass']
    assert culling.SORT_ID == 'library_culling'
