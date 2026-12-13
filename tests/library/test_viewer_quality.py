"""``quality_of`` and ``read_focus``: the smile count, the blur cause and the focus map a viewer is served (plan 17
sections 3.7 item 3, 5 and 6). Faces off or covered in the app serve no face fact and no face region."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos.library_memory_reads import FaceTraits
from src.domain.blur_cause import FACES_SOFT_WORDS
from src.domain.focus_grid import FocusGrid
from src.domain.focus_targets import FaceFacts, SubjectFacts
from src.services.library import focus, viewer_quality


PROJECT = uuid.uuid4()
SESSION: Any = None
SIZE = 10
FACE_BOX = (0.0, 0.0, 0.5, 0.5)
CAR_BOX = (0.5, 0.5, 1.0, 1.0)


def _grid() -> FocusGrid:
    """Sharp everywhere except the top left quarter, which is soft."""
    cells = bytearray([200]) * (SIZE * SIZE)
    for r in range(5):
        for c in range(5):
            cells[r * SIZE + c] = 30
    return FocusGrid(SIZE, SIZE, bytes(cells))


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'grid': _grid(), 'traits_read': 0, 'faces_read': 0, 'blur_max': 60.0}

    async def traits(_s: Any, _p: Any, keys: Any) -> list[FaceTraits]:
        state['traits_read'] += 1
        return [FaceTraits(k, 3, 1, 2) for k in keys]

    async def grids(_s: Any, keys: Any) -> dict[int, FocusGrid]:
        return {k: state['grid'] for k in keys if state['grid'] is not None}

    async def faces(_s: Any, _p: Any, keys: Any) -> dict[int, list[FaceFacts]]:
        state['faces_read'] += 1
        return {k: [FaceFacts(1, FACE_BOX, 10.0, 80)] for k in keys}

    async def subjects(_s: Any, _p: Any, keys: Any) -> dict[int, SubjectFacts]:
        return {k: SubjectFacts('car', CAR_BOX) for k in keys}

    async def limit(_s: Any, _p: Any) -> float:
        return state['blur_max']

    monkeypatch.setattr(viewer_quality.traits_reads, 'face_traits', traits)
    monkeypatch.setattr(viewer_quality.blur_causes.repo, 'focus_grids_of', grids)
    monkeypatch.setattr(viewer_quality.blur_causes.focus_reads, 'focus_faces', faces)
    monkeypatch.setattr(viewer_quality.blur_causes.focus_reads, 'main_subjects', subjects)
    monkeypatch.setattr(viewer_quality.culling_profile, 'blur_limit', limit)
    monkeypatch.setattr(focus.repo, 'focus_grids_of', grids)
    monkeypatch.setattr(focus.reads, 'focus_faces', faces)
    monkeypatch.setattr(focus.reads, 'main_subjects', subjects)
    monkeypatch.setattr(focus.culling_profile, 'blur_limit', limit)

    async def shown(*_a: Any) -> bool:
        return state.setdefault('shown', True)

    async def styles(*_a: Any) -> dict[str, str]:
        return {}

    monkeypatch.setattr(focus, 'faces_are_shown', shown)
    monkeypatch.setattr(focus, 'surface_styles', styles)
    return state


@pytest.mark.asyncio
async def test_a_shown_face_gives_the_smile_count_and_the_faces_cause(
    world: dict[str, Any],
) -> None:
    got = (await viewer_quality.quality_of(SESSION, PROJECT, [1], faces_shown=True))[1]
    assert got.smiles == (2, 3)
    assert got.cause is not None
    assert (got.cause.code, got.cause.sentence) == ('faces_soft', FACES_SOFT_WORDS)
    assert [f.label for f in got.facts()] == ['Why it is soft', 'Smiles']


@pytest.mark.asyncio
async def test_faces_off_or_covered_read_no_trait_and_no_face_and_fall_back_to_the_subject(
    world: dict[str, Any],
) -> None:
    got = (await viewer_quality.quality_of(SESSION, PROJECT, [1], faces_shown=False))[1]
    assert (world['traits_read'], world['faces_read']) == (0, 0)
    assert got.smiles is None
    assert all(f.label != 'Smiles' for f in got.facts())
    # The subject (the car) is sharp, the soft quarter is not the subject: no face cause is invented.
    assert got.cause is None or got.cause.sentence != FACES_SOFT_WORDS


@pytest.mark.asyncio
async def test_a_library_with_no_blur_limit_has_no_cause(world: dict[str, Any]) -> None:
    world['blur_max'] = 0.0
    got = (await viewer_quality.quality_of(SESSION, PROJECT, [1], faces_shown=True))[1]
    assert got.cause is None


@pytest.mark.asyncio
async def test_a_photo_with_no_grid_has_no_cause_and_every_key_is_answered(
    world: dict[str, Any],
) -> None:
    world['grid'] = None
    got = await viewer_quality.quality_of(SESSION, PROJECT, [1, 2], faces_shown=True)
    assert sorted(got) == [1, 2]
    assert got[1].cause is None


@pytest.mark.asyncio
async def test_the_focus_map_serves_the_grid_the_face_region_and_the_cause(
    world: dict[str, Any],
) -> None:
    got = await focus.read_focus(SESSION, PROJECT, 1)
    assert (got.cols, got.rows, len(got.cells)) == (SIZE, SIZE, SIZE * SIZE)
    assert 0 <= min(got.cells) <= max(got.cells) <= 255
    assert [(r.kind, r.label, r.box) for r in got.regions] == [('face', 'Face 1', list(FACE_BOX))]
    assert got.cause is not None
    assert got.cause.sentence == FACES_SOFT_WORDS
    assert (got.legend.soft, got.legend.sharp) == ('Soft', 'Sharp')


@pytest.mark.asyncio
async def test_a_photo_with_no_grid_is_the_404_grid_absent_and_nothing_is_computed(
    world: dict[str, Any],
) -> None:
    world['grid'] = None
    with pytest.raises(RequestRejectedError) as caught:
        await focus.read_focus(SESSION, PROJECT, 1)
    assert caught.value.status_code == 404
    assert 'grid_absent' in str(caught.value.detail)


@pytest.mark.asyncio
async def test_with_faces_off_or_covered_no_face_region_is_served_and_no_face_is_read(
    world: dict[str, Any],
) -> None:
    world['shown'] = False
    got = await focus.read_focus(SESSION, PROJECT, 1)
    assert world['faces_read'] == 0
    assert [r.kind for r in got.regions] == ['subject']
    assert got.regions[0].label == 'Main subject: car'
    assert all(r.kind != 'face' for r in got.regions)
    assert got.cause is None or got.cause.sentence != FACES_SOFT_WORDS
