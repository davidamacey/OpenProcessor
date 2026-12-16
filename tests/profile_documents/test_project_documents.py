"""What each project takes of the imported region profile, item text and prompt packs (plan 25 card E9a): a decision
over what the project holds, no database. The write itself is ``tests/db/test_profile_import_write.py``.

The cases are the ones 0.7.0 ran differently per project: a project with its own profile still got the deployment's
item text values, and a project whose pack axis was off still got the ``OP_PROMPT_PACK_PATH`` pack."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.config.detection_profile import DetectionProfile
from src.db.repos.config_base import ActiveRef
from src.services.settings_import import profile_documents as pd, project_documents as pjd


ROOT = Path(__file__).resolve().parents[2]
PLATE = str(ROOT / 'examples' / 'region_profiles' / 'license_plate.json')
PACK = str(ROOT / 'data' / 'prompt_pack.example.json')
WHEEL = str(ROOT / 'examples' / 'prompt_packs' / 'vehicle_wheel.json')
ITEM_OFF = {'OP_ITEM_TEXT_ENABLED': 'false', 'OP_ITEM_TEXT_MIN_CONFIDENCE': '0.8'}


def doc(name: str, body: dict[str, Any], revision: int = 1, current: int | None = None) -> Any:
    return SimpleNamespace(
        id=uuid.uuid4(),
        name=name,
        body=body,
        revision=revision,
        current_revision=current or revision,
    )


def ref(axis: str, d: Any, revision: int | None = 1) -> ActiveRef:
    return ActiveRef(axis, 'active', d.id, 'k', d.name, revision)


def off(axis: str) -> ActiveRef:
    return ActiveRef(axis, 'off')


def view(**held: Any) -> pjd.ProjectView:
    return pjd.ProjectView(
        profile_ref=held.get('profile_ref'),
        active_profile=held.get('active_profile'),
        profile_docs=held.get('profile_docs', {}),
        pack_ref=held.get('pack_ref'),
        pack_docs=held.get('pack_docs', {}),
    )


def profile_values(**extra: str) -> dict[str, str]:
    return {'OP_REGION_PROFILE_PATH': PLATE, **extra}


def own_body() -> dict[str, Any]:
    """A profile a person made on the Region profiles screen: no item text keys of its own."""
    body = pd.documents_of({'OP_REGION_DETECTION_DETECTOR_MODEL': 'own'}).profile
    assert body is not None
    return {k: v for k, v in body.items() if not k.startswith('item_text')}


def test_a_never_activated_project_gets_the_profile_as_a_document_and_activates_it() -> None:
    documents = pd.documents_of(profile_values(**ITEM_OFF))
    plan, problems = pjd.decide(view(), documents)
    assert problems == []
    step = plan.profile
    assert step is not None
    assert (step.name, step.doc, step.expected_active) == ('license_plate', None, None)
    assert step.body is not None
    assert (step.body['item_text_enabled'], step.body['item_text_min_confidence']) == (False, 0.8)


def test_a_project_with_its_own_profile_gets_the_item_text_values_in_a_new_revision() -> None:
    own = doc('mine', own_body(), revision=2)
    documents = pd.documents_of(ITEM_OFF)
    plan, problems = pjd.decide(
        view(profile_ref=ref('detection_profile', own, 2), active_profile=own), documents
    )
    assert problems == []
    step = plan.profile
    assert step is not None
    assert step.name == 'mine'
    assert step.body == {
        **own.body,
        'item_text_enabled': False,
        'item_text_min_confidence': 0.8,
    }
    assert step.expected_active == {'name': 'mine', 'revision': 2}
    assert plan.holds_profile is True


def test_an_active_profile_that_has_item_text_keys_is_never_changed() -> None:
    own = doc('mine', {**own_body(), 'item_text_enabled': True, 'item_text_min_confidence': 0.3})
    plan, _ = pjd.decide(
        view(profile_ref=ref('detection_profile', own), active_profile=own),
        pd.documents_of(ITEM_OFF),
    )
    assert plan.profile is None


def test_only_the_missing_item_text_key_is_added() -> None:
    own = doc('mine', {**own_body(), 'item_text_enabled': True})
    plan, _ = pjd.decide(
        view(profile_ref=ref('detection_profile', own), active_profile=own),
        pd.documents_of(ITEM_OFF),
    )
    assert plan.profile is not None
    assert plan.profile.body == {**own.body, 'item_text_min_confidence': 0.8}


def test_no_item_text_values_leave_an_active_profile_alone() -> None:
    own = doc('mine', own_body())
    plan, _ = pjd.decide(
        view(profile_ref=ref('detection_profile', own), active_profile=own),
        pd.documents_of(profile_values()),
    )
    assert plan.profile is None


def test_the_environment_profile_activated_by_name_is_replaced_by_the_imported_body() -> None:
    stale = doc('license_plate', own_body())
    documents = pd.documents_of(profile_values())
    plan, _ = pjd.decide(
        view(profile_ref=ref('detection_profile', stale, None), active_profile=stale), documents
    )
    assert plan.profile is not None
    assert plan.profile.body == documents.profile
    assert plan.profile.expected_active == {'name': 'license_plate', 'revision': None}


def test_an_explicitly_off_profile_axis_is_left_alone() -> None:
    plan, problems = pjd.decide(
        view(profile_ref=off('detection_profile')), pd.documents_of(profile_values(**ITEM_OFF))
    )
    assert (plan.profile, problems, plan.holds_profile) == (None, [], False)


def test_the_same_document_already_there_is_activated_as_it_is() -> None:
    documents = pd.documents_of(profile_values())
    existing = doc('license_plate', documents.profile or {}, revision=3)
    plan, problems = pjd.decide(view(profile_docs={'license_plate': existing}), documents)
    assert problems == []
    assert plan.profile is not None
    assert (plan.profile.doc, plan.profile.body) == (existing, None)


def test_a_document_of_that_name_with_other_values_moves_the_import_to_the_fixed_name() -> None:
    documents = pd.documents_of(profile_values())
    other = doc('license_plate', own_body())
    plan, problems = pjd.decide(view(profile_docs={'license_plate': other}), documents)
    assert problems == []
    assert plan.profile is not None
    assert plan.profile.name == 'deployment-default'
    assert plan.profile.doc is None


def test_both_names_taken_by_other_values_refuses_naming_the_variables() -> None:
    documents = pd.documents_of(profile_values())
    taken = {n: doc(n, own_body()) for n in ('license_plate', 'deployment-default')}
    plan, problems = pjd.decide(view(profile_docs=taken), documents)
    assert plan.profile is None
    assert [names for names, _ in problems] == [documents.profile_names]


def test_the_default_pack_is_activated_where_no_pack_is() -> None:
    documents = pd.documents_of({'OP_PROMPT_PACK_PATH': PACK, 'OP_PROMPT_PACK_PATHS': WHEEL})
    plan, problems = pjd.decide(view(), documents)
    assert problems == []
    assert [(s.pack.name, s.create, s.activate) for s in plan.packs] == [
        ('warehouse_pallet_v1', True, True),
        ('vehicle_wheel', True, False),
    ]


def test_a_project_whose_pack_axis_is_off_gets_the_default_pack_as_0_7_0_ran_it() -> None:
    documents = pd.documents_of({'OP_PROMPT_PACK_PATH': PACK})
    plan, _ = pjd.decide(view(pack_ref=off('prompt_pack')), documents)
    assert [(s.create, s.activate) for s in plan.packs] == [(True, True)]


def test_a_project_with_an_active_pack_keeps_it_and_still_gets_the_document() -> None:
    mine = doc('mine', {})
    plan, _ = pjd.decide(
        view(pack_ref=ref('prompt_pack', mine)), pd.documents_of({'OP_PROMPT_PACK_PATH': PACK})
    )
    assert [(s.create, s.activate) for s in plan.packs] == [(True, False)]


def test_a_rerun_finds_everything_in_place_and_plans_no_write() -> None:
    documents = pd.documents_of(profile_values(**ITEM_OFF) | {'OP_PROMPT_PACK_PATH': PACK})
    assert documents.profile is not None
    pack = documents.packs[0]
    imported = doc('license_plate', documents.profile)
    stored_pack = doc(pack.name, pack.body)
    plan, problems = pjd.decide(
        view(
            profile_ref=ref('detection_profile', imported),
            active_profile=imported,
            pack_ref=ref('prompt_pack', stored_pack),
            pack_docs={pack.name: stored_pack},
        ),
        documents,
    )
    assert (problems, plan.writes) == ([], False)


def test_a_pack_document_of_that_name_with_other_contents_is_refused_when_it_would_be_activated() -> (
    None
):
    documents = pd.documents_of({'OP_PROMPT_PACK_PATH': PACK})
    pack = documents.packs[0]
    other = doc(pack.name, {'prompt': 'something else'})
    plan, problems = pjd.decide(view(pack_docs={pack.name: other}), documents)
    assert [names for names, _ in problems] == [('OP_PROMPT_PACK_PATH',)]
    assert plan.packs == ()
    kept, none = pjd.decide(
        view(pack_docs={pack.name: other}, pack_ref=ref('prompt_pack', other)), documents
    )
    assert none == []
    assert [(s.create, s.activate) for s in kept.packs] == [(False, False)]


def _plans(*holds: bool) -> list[tuple[uuid.UUID, pjd.Plan]]:
    return [(uuid.uuid4(), pjd.Plan(None, (), h)) for h in holds]


def test_item_text_that_differs_from_the_default_is_refused_when_no_project_holds_a_profile() -> (
    None
):
    documents = pd.documents_of({'OP_ITEM_TEXT_ENABLED': 'false'})
    problems = pjd.unreachable_item_text(_plans(False, False), documents)
    assert [names for names, _ in problems] == [('OP_ITEM_TEXT_ENABLED',)]


def test_item_text_is_not_refused_when_one_project_holds_a_profile_or_the_value_is_the_default() -> (
    None
):
    assert pjd.unreachable_item_text(_plans(False, True), pd.documents_of(ITEM_OFF)) == []
    default = pd.documents_of(
        {'OP_ITEM_TEXT_ENABLED': 'true', 'OP_ITEM_TEXT_MIN_CONFIDENCE': '0.5'}
    )
    assert DetectionProfile(name='x').item_text_enabled is True
    assert pjd.unreachable_item_text(_plans(False), default) == []
    assert pjd.unreachable_item_text([], pd.documents_of(ITEM_OFF)) == []
