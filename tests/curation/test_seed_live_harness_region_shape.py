"""The live-harness seed builds objects the record accepts: ids, boxes with their vectors, claims."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from scripts.curation.seed_live_harness import (
    CLASS_NAMES,
    COHORTS,
    _Analysers,
    _build_items,
    _found_object,
    _person_claims,
    _region_fields,
    _write_images,
    seed_crop_id,
)
from src.domain.claim_kinds import ClaimKind
from src.domain.wire_ids import to_uuid


DIM = 8
ANALYSERS = _Analysers(detector=1, classifier=2, probe=3, region=4, renditions=5)


def _items() -> tuple[list[dict], dict[str, int]]:
    registry_ids = {name: 100 + i for i, name in enumerate(CLASS_NAMES)}
    with tempfile.TemporaryDirectory() as root:
        images = _write_images(Path(root), 4)
    return _build_items(DIM, images, registry_ids), registry_ids


@pytest.mark.parametrize('region', ['detected', 'false_positive'])
@pytest.mark.parametrize('global_index', [0, 1, 2])
def test_every_seeded_box_has_a_vector_of_the_space_dimension(
    region: str, global_index: int
) -> None:
    vec = np.random.default_rng(0).normal(size=DIM)
    vec /= np.linalg.norm(vec)
    fields = _region_fields(region, global_index=global_index, vector=vec)
    assert fields['boxes']
    assert all(len(b['vector']) == DIM for b in fields['boxes'])
    assert len({b['box_id'] for b in fields['boxes']}) == len(fields['boxes'])


def test_seeded_items_carry_the_registry_id_of_their_class_name() -> None:
    """A registry that already holds the region class hands the shipping classes ids from 1, so an
    item's class_id is the id the registry gave its name, never the name's position (class
    identity is the name)."""
    docs, registry_ids = _items()
    labelled = [d for d in docs if d['class_name'] is not None]
    assert labelled
    assert all(d['class_id'] == registry_ids[d['class_name']] for d in labelled)


def test_seed_crop_ids_are_distinct_wire_ids_and_repeat() -> None:
    docs, _ = _items()
    ids = [d['crop_id'] for d in docs]
    assert len(set(ids)) == len(ids) == sum(c.size for c in COHORTS)
    assert all(to_uuid(i) for i in ids)
    assert ids[0] == seed_crop_id('cls0', 0)


def test_machine_class_is_an_opinion_and_a_person_class_is_a_claim() -> None:
    docs, registry_ids = _items()
    machine = next(d for d in docs if d['class_source'] == 'secondary_model')
    person = next(d for d in docs if d['class_source'] == 'human')
    opinions = _found_object(machine, ANALYSERS, registry_ids).results['class_opinions']
    assert [o['class_name'] for o in opinions] == [machine['class_name']]
    assert 'class_opinions' not in _found_object(person, ANALYSERS, registry_ids).results
    photos = {d['image_id']: n for n, d in enumerate(docs)}
    claims = _person_claims([person], photos)
    assert [c.kind for c in claims] == [ClaimKind.CLASS_SET]


def test_excluded_items_are_excluded_by_claim_and_region_items_carry_their_boxes() -> None:
    docs, registry_ids = _items()
    photos = {d['image_id']: n for n, d in enumerate(docs)}
    excluded = next(d for d in docs if d['excluded'])
    assert [c.kind for c in _person_claims([excluded], photos)] == [ClaimKind.EXCLUDED]
    region = next(d for d in docs if 'boxes' in d)
    results = _found_object(region, ANALYSERS, registry_ids).results
    assert len(results['region_boxes']) == len(region['boxes'])
    assert results['item_region_results'][0]['status'] == region['region_status']
