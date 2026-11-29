"""An active ref serves the words for its name: a pack or profile is spelt out from its id, a VLM
endpoint by its own name (the built-in one is "Built-in VLM", not "Env")."""

from __future__ import annotations

from src.schemas.curation.config_common import ActiveRef
from src.services.config_store.activation_view import endpoint_ref


def test_a_pack_or_profile_is_spelt_out_from_its_id() -> None:
    ref = ActiveRef(name='generic_item_v1', revision=3)
    assert ref.display_name == 'Generic item v1'
    assert ref.model_dump()['name'] == 'generic_item_v1'


def test_a_ref_with_no_name_has_no_words() -> None:
    assert ActiveRef().display_name is None


def test_a_name_set_by_the_caller_is_kept() -> None:
    assert ActiveRef(name='x', display_name='Chosen').display_name == 'Chosen'


def test_the_built_in_endpoint_is_named_as_such_and_another_by_its_id() -> None:
    assert endpoint_ref('env', None).display_name == 'Built-in VLM'
    assert endpoint_ref('cloud-vlm', 4).display_name == 'Cloud VLM'
