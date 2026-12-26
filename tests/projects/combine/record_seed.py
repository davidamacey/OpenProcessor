"""What a combine source holds beyond labels: dismissals, scores, region boxes, a position, the same
photo in several projects. Seeds for ``RecordWorld`` sources, through the production writers.

A person's decision (a dismissal, a flag, an audit sample) is an act of a human operation, as the
routes run it (``Harness.person``). A machine result is a row of the table the stage writes,
through ``apply`` (the path every result writer takes: the rows, then the fold). Nothing here
inserts into ``item_state`` or ``claims`` directly.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.config.project_context import bind_project
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.fold_load import load_registry
from src.db.repos.items import item_keys_by_crop_id
from src.db.repos.results import ResultWrite
from src.db.session import async_session_factory, project_tx
from src.domain import claim_builders
from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
from src.domain.fold_class import freeze_machine_class
from src.services.config_store.documents import activate, save_config
from src.services.record.apply import apply
from src.services.record.context import fold_context
from src.services.record.human import Act


if TYPE_CHECKING:
    from collections.abc import Callable

    from src.domain.claim_builders import ItemView
    from src.domain.claims import ClaimDraft

    from .world import RecordWorld

_ANALYSER_KIND = {
    'class_opinions': 'vlm',
    'item_scores': 'score',
    'item_projections': 'projection',
    'probe_predictions': 'probe',
    'item_region_results': 'region_stage',
    'region_boxes': 'region_stage',
    'box_texts': 'text_reader',
}


def located(latitude: float, longitude: float) -> CaptureMetadata:
    """A capture read with a GPS fix, for ``RecordWorld.add_image(capture=...)``."""
    return CaptureMetadata(
        exif_status='ok',
        location=CaptureLocation(latitude, longitude, altitude_m=12.0),
        has_location=True,
    )


async def same_photo(
    world: RecordWorld, specs: dict[str, list[dict[str, Any]]], *, seed: int
) -> dict[str, tuple[str, list[str]]]:
    """The same bytes as a photo of each project in ``specs`` (its items by project): the
    duplicate a combine merges. Returns each project's image id and crop ids."""
    return {
        slug: await world.add_image(slug, seed=seed, items=items) for slug, items in specs.items()
    }


# ------------------------------------------------------------- a person's acts


async def _act(
    world: RecordWorld,
    slug: str,
    kind: str,
    crop: str,
    make: Callable[[ItemView, str], list[ClaimDraft]],
) -> None:
    async def build_for(_session: Any, op_id: str) -> Any:
        def build(seen: Any) -> Act:
            return Act(make(seen.view, op_id))

        return build

    with world.bound(slug) as harness:
        await harness.person(kind, [crop], build_for)


async def dismiss_vlm(world: RecordWorld, slug: str, crop: str, class_name: str) -> None:
    """A person rejects the VLM's suggestion ``class_name`` on the item."""
    hint = world.registry_ids(slug).get(class_name)
    await _act(
        world,
        slug,
        'vlm_dismiss',
        crop,
        lambda view, op: claim_builders.vlm_dismiss(
            view, class_name=class_name, class_id_hint=hint, op_id=op
        ),
    )


async def clear_class(world: RecordWorld, slug: str, crop: str) -> None:
    """A person clears the item's class, recording the machine results they see, as the route does."""

    async def build_for(_session: Any, op_id: str) -> Any:
        def build(seen: Any) -> Act:
            return Act(claim_builders.clear_class(seen.view, hidden=seen.hidden(), op_id=op_id))

        return build

    with world.bound(slug) as harness:
        await harness.person('unlabel', [crop], build_for)


async def freeze(world: RecordWorld, slug: str, crop: str) -> None:
    """A person freezes the item with the machine class it shows, as the freeze route does."""
    pid = _pid(world, slug)
    with world.bound(slug) as harness:
        async with async_session_factory()() as session, project_tx(session, pid):
            registry = await load_registry(session, pid)
            settings = (await fold_context(session, pid)).settings

        async def build_for(_session: Any, op_id: str) -> Any:
            def build(seen: Any) -> Act:
                machine = freeze_machine_class(seen.inputs, registry, settings)
                return Act(
                    claim_builders.holdout_freeze(
                        seen.view, freeze_id=str(uuid.uuid4()), machine_class=machine, op_id=op_id
                    )
                )

            return build

        await harness.person('holdout_freeze', [crop], build_for)


async def move(world: RecordWorld, slug: str, crop: str) -> None:
    """A person moves the item to another cluster: it stops being a person's class."""
    await _act(
        world,
        slug,
        'move',
        crop,
        lambda view, op: claim_builders.move_to_cluster(
            view, partition_id=str(uuid.uuid4()), cluster_uid=str(uuid.uuid4()), op_id=op
        ),
    )


async def dismiss_probe(world: RecordWorld, slug: str, crop: str, class_name: str) -> None:
    """A person rejects the probe's class ``class_name`` on the item."""
    probe = await _analyser(world, slug, 'probe')
    await _act(
        world,
        slug,
        'probe_dismiss',
        crop,
        lambda view, op: claim_builders.probe_dismiss(
            view, class_name=class_name, probe_analyser_id=probe, op_id=op
        ),
    )


async def dismiss_review(world: RecordWorld, slug: str, crop: str) -> None:
    """A person dismisses the item from the review queue."""
    await _act(
        world,
        slug,
        'dismiss',
        crop,
        lambda view, op: claim_builders.review_dismiss(view, op_id=op),
    )


async def flag_new_class(world: RecordWorld, slug: str, crop: str, note: str) -> None:
    """A person says the item needs a class the project lacks."""
    await _act(
        world,
        slug,
        'flag_new_class',
        crop,
        lambda view, op: claim_builders.flag_new_class(view, note=note, op_id=op),
    )


async def sample_for_audit(world: RecordWorld, slug: str, crop: str, label: str) -> None:
    """An audit batch draws the item, its label ``label`` under audit."""
    await _act(
        world,
        slug,
        'audit_start',
        crop,
        lambda view, op: claim_builders.audit_sample(
            view, batch_id=str(uuid.uuid4()), label_name=label, label_source='human', op_id=op
        ),
    )


# ---------------------------------------------------------- a machine's results


async def _analyser(world: RecordWorld, slug: str, kind: str) -> int:
    with world.bound(slug):
        async with async_session_factory()() as session, project_tx(session, _pid(world, slug)):
            return await get_or_create_analyser(
                session, kind=kind, name=f'seed-{kind}', version='1', params={}
            )


def _pid(world: RecordWorld, slug: str) -> uuid.UUID:
    project = world.records[slug].id
    assert project is not None
    return project


async def _write(world: RecordWorld, slug: str, crop: str, rows: dict[str, dict[str, Any]]) -> None:
    """One row per table for the item, written as an analyser's run (``apply`` folds it)."""
    pid = _pid(world, slug)
    with world.bound(slug):
        async with async_session_factory()() as session, project_tx(session, pid):
            key = (await item_keys_by_crop_id(session, pid, [crop]))[crop]
            writes = []
            for table, row in rows.items():
                analyser = await get_or_create_analyser(
                    session,
                    kind=_ANALYSER_KIND[table],
                    name=f'seed-{table}',
                    version='1',
                    params={},
                )
                writes.append(
                    ResultWrite(table, [{'item_key': key, 'analyser_id': analyser, **row}])
                )
            await apply(
                session,
                pid,
                results=writes,
                item_keys=[key],
                context=await fold_context(session, pid),
            )


async def region_profile(world: RecordWorld, slug: str) -> None:
    """Activate a region profile in the project, as the activate route leaves it (a fold that
    reads box texts is refused without one)."""
    with bind_project(world.records[slug]):
        saved, _ = await save_config(
            kind='region_profile',
            name='seed',
            body={'max_regions_per_item': 3},
            expected_revision=None,
        )
        await activate(
            axis='detection_profile', name='seed', revision=saved.revision, expected_active=None
        )


async def vlm_opinion(
    world: RecordWorld, slug: str, crop: str, class_name: str, *, source: str = 'vlm'
) -> None:
    """The VLM answered ``class_name`` for the item (a machine class, nobody has validated);
    ``source`` writes it as another machine opinion of the item instead."""
    hint = world.registry_ids(slug).get(class_name)
    row = {'source': source, 'class_name': class_name, 'class_id_hint': hint, 'outcome': 'matched'}
    await _write(world, slug, crop, {'class_opinions': {**row, 'confidence': 0.8}})


async def scores(
    world: RecordWorld, slug: str, crop: str, *, uniqueness: float, xy: tuple[float, float]
) -> None:
    """A score, a projection and a probe prediction for the item."""
    await _write(
        world,
        slug,
        crop,
        {
            'item_scores': {'kind': 'uniqueness', 'score': uniqueness},
            'item_projections': {'x': xy[0], 'y': xy[1]},
            'probe_predictions': {'class_name': 'car', 'confidence': 0.7, 'entropy': 0.3},
        },
    )


async def machine_box(
    world: RecordWorld, slug: str, crop: str, bbox: list[float], text: str
) -> None:
    """What the region stage writes for an item it found one region on: the item's outcome, the box it
    proposed and the text the reader read in it (the fold refuses readings without an active region
    profile: see :func:`region_profile`)."""
    box = {'box_id': 'b1', 'region_seq': 1, 'bbox': bbox, 'state': 'proposed', 'score': 0.9}
    await _write(
        world,
        slug,
        crop,
        {
            'item_region_results': {'status': 'detected'},
            'region_boxes': {**box, 'detector': 'seed', 'detector_version': '1'},
            'box_texts': {'box_id': 'b1', 'reader': 'ocr', 'text': text},
        },
    )
