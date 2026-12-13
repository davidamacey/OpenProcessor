"""The viewer's served places to look and pictures to load: faces that are covered or off are never a target."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.domain.focus_targets import FaceFacts, SubjectFacts
from src.services.library import viewer_facts
from src.services.library.viewer_facts import Focus


if TYPE_CHECKING:
    from src.domain.redaction_track import Style


PROJECT = uuid.uuid4()
SESSION: Any = None
FACE = FaceFacts(face_key=1, box=(0.1, 0.1, 0.2, 0.2), sharpness=9.0, side_px=80)
CAR = SubjectFacts(class_name='car', box=(0.3, 0.3, 0.9, 0.8))


class Store:
    """Stands in for the repository and the library settings; records which statements ran."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, library_faces: bool = True) -> None:
        self.asked: list[str] = []

        async def faces(_s: Any, _p: Any, keys: Any) -> dict[int, list[FaceFacts]]:
            self.asked.append('faces')
            return {k: [FACE] for k in keys}

        async def subjects(_s: Any, _p: Any, keys: Any) -> dict[int, SubjectFacts]:
            self.asked.append('subjects')
            return dict.fromkeys(keys, CAR)

        async def values(_s: Any, _p: Any) -> Any:
            return SimpleNamespace(faces_enabled=library_faces)

        monkeypatch.setattr(viewer_facts.reads, 'focus_faces', faces)
        monkeypatch.setattr(viewer_facts.reads, 'main_subjects', subjects)
        monkeypatch.setattr(viewer_facts.settings, 'read_values', values)
        monkeypatch.setenv('OP_FACES_ENABLED', 'true')


@pytest.mark.asyncio
async def test_faces_with_an_in_app_action_of_show_are_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = Store(monkeypatch)
    shown = await viewer_facts.faces_are_shown(SESSION, PROJECT, {})
    got = await viewer_facts.focus_of(SESSION, PROJECT, [7], faces_shown=shown)
    assert [(t.kind, t.label) for t in got[7].targets] == [
        ('face', 'Sharpest face'),
        ('subject', 'Main subject: car'),
    ]
    assert store.asked == ['faces', 'subjects']


@pytest.mark.asyncio
@pytest.mark.parametrize('style', ['blur', 'cover'])
async def test_a_covered_face_is_no_target_and_is_not_even_read(
    monkeypatch: pytest.MonkeyPatch, style: Style
) -> None:
    store = Store(monkeypatch)
    shown = await viewer_facts.faces_are_shown(SESSION, PROJECT, {'face': style})
    got = await viewer_facts.focus_of(SESSION, PROJECT, [7], faces_shown=shown)
    assert shown is False
    assert [t.kind for t in got[7].targets] == ['subject']
    assert 'faces' not in store.asked


@pytest.mark.asyncio
async def test_faces_off_for_the_library_means_no_face_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = Store(monkeypatch, library_faces=False)
    shown = await viewer_facts.faces_are_shown(SESSION, PROJECT, {})
    got = await viewer_facts.focus_of(SESSION, PROJECT, [7], faces_shown=shown)
    assert shown is False
    assert [t.kind for t in got[7].targets] == ['subject']
    assert 'faces' not in store.asked


@pytest.mark.asyncio
async def test_faces_off_for_the_deployment_means_no_face_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Store(monkeypatch)
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    assert await viewer_facts.faces_are_shown(SESSION, PROJECT, {}) is False


@pytest.mark.asyncio
async def test_a_plate_style_alone_does_not_hide_faces(monkeypatch: pytest.MonkeyPatch) -> None:
    Store(monkeypatch)
    assert await viewer_facts.faces_are_shown(SESSION, PROJECT, {'plate': 'blur'}) is True


@pytest.mark.asyncio
async def test_the_sharpness_of_the_sharpest_shown_face_is_served_for_the_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Store(monkeypatch)
    shown = await viewer_facts.focus_of(SESSION, PROJECT, [7], faces_shown=True)
    hidden = await viewer_facts.focus_of(SESSION, PROJECT, [7], faces_shown=False)
    assert shown[7].face_sharpness == 9.0
    assert hidden[7].face_sharpness is None


@pytest.mark.asyncio
async def test_every_asked_photo_is_in_the_answer_even_with_no_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Store(monkeypatch)

    async def none(*_a: Any) -> dict[int, Any]:
        return {}

    monkeypatch.setattr(viewer_facts.reads, 'focus_faces', none)
    monkeypatch.setattr(viewer_facts.reads, 'main_subjects', none)
    assert await viewer_facts.focus_of(SESSION, PROJECT, [3, 4], faces_shown=True) == {
        3: Focus([], None),
        4: Focus([], None),
    }


def test_the_levels_carry_the_cache_key_and_the_editors_cuts() -> None:
    got = viewer_facts.levels_of('/curation/projects/p', 'a' * 32, 'k1', 6000, 4000)
    assert [(lv.url.split('/')[-1], lv.width, lv.height) for lv in got] == [
        ('preview?c=k1', 1600, 1067),
        ('file?max_dim=2560&c=k1', 2560, 1707),
        ('file?max_dim=4096&c=k1', 4096, 2731),
        ('file?max_dim=8192&c=k1', 6000, 4000),
    ]
    assert got[1].url == f'/curation/projects/p/images/{"a" * 32}/file?max_dim=2560&c=k1'
