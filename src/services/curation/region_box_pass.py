"""The stored box-list write for one detection pass.

One function, :func:`box_pass_update`, decides what a pass's resolved boxes
become on top of the item's CURRENT stored doc: which stored boxes survive,
the real ids minted against the live ``region_box_seq`` high-water mark, the
derived item status, and the box-list fields (``boxes_write_fields``). The two test-on-crop
previews call it against the stored item to show the write; nothing is stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from src.config.region_fields import RegionFields, get_region_fields
from src.domain.region_boxes import (
    RegionBox,
    boxes_write_fields,
    derive_status,
    finalize_box_ids,
    is_human_owned,
    merge_boxes_for_write,
    read_boxes,
    stale_verdict_ids,
)
from src.services.curation.class_sources import (
    VLM_UNMATCHED_CLASS_SOURCE,
    class_write_locked,
    unmatched_class_clear,
)


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.config.region_state import RegionStatus


MAX_REGION_CHAIN_ENTRIES = 16

#: The class fields a preview write drops for an item whose class is locked.
CLASS_WRITE_FIELDS = frozenset(
    {
        'class_id',
        'class_name',
        'class_source',
        'label_source',
        'class_validated',
        'vlm_confidence',
        'vlm_raw_class',
        'vlm_raw_label',
        'vlm_proposed_class',
        'vlm_class_attempted_at',
        'vlm_class_empty_reason',
        'needs_new_class',
        'class_detector',
        'class_detector_version',
        'class_labeler',
        'class_labeled_at',
    }
)


@dataclass(frozen=True)
class BoxPassResult:
    #: The merged list BEFORE placeholder ids became real ones (the
    #: embedding step aligns its entries by position with ``finalized``).
    merged: list[RegionBox]
    finalized: list[RegionBox]
    #: ``{F.status, F.boxes, F.count, ...}``: the fields to write.
    update: dict[str, Any]
    #: Pass boxes whose verdict was dropped because a human changed that box
    #: after the pass read it. A caller writing item-level fields derived from
    #: the verdicts (verified, verifier, embeddings, events) must not write
    #: them when this is non-empty.
    dropped: frozenset[str] = frozenset()


def box_pass_update(
    current: dict[str, Any],
    pending: Sequence[RegionBox],
    *,
    reverify: bool,
    merge_machine_boxes: bool,
    baseline: Sequence[RegionBox] | None,
    status: RegionStatus | None,
    empty_status: RegionStatus | None,
    F: RegionFields | None = None,
) -> BoxPassResult:
    """Resolve ``pending`` against the stored doc ``current``.

    ``reverify``: the pass re-verified stored ``proposed`` boxes; every other
    stored sibling survives by id, and ``baseline`` (the snapshot the pass
    read before its VLM call) detects a box a human moved or deleted meanwhile.
    ``merge_machine_boxes``: a fresh detection pass keeps only the boxes a
    human owns and replaces every machine-sourced one. Neither: ``pending``
    is the whole list. ``status`` (when not ``None``) overrides the derived
    item status; otherwise it is derived from the final list, with
    ``empty_status`` for an empty one; a pass with neither is a caller bug.

    The fresh-detection rule is: a new answer to "where are
    the regions?" is not a partial update, so a stale MACHINE-sourced box (a
    prior pass's sanity-gate reject, say) must not accumulate and keep
    overriding the derived status; boxes a human created or acted on
    (``is_human_owned``) are never dropped.
    """
    if status is None and empty_status is None:
        msg = 'a box pass needs a status or an empty_status'
        raise ValueError(msg)
    F = F or get_region_fields()
    stored_now = read_boxes(current, F)
    dropped: frozenset[str] = frozenset()
    if reverify:
        dropped = stale_verdict_ids(stored_now, pending, baseline)
        merged = merge_boxes_for_write(stored_now, pending, baseline=baseline)
    elif merge_machine_boxes:
        keep = [b for b in stored_now if is_human_owned(b)]
        merged = [*keep, *pending]
    else:
        merged = list(pending)
    finalized = finalize_box_ids(merged, existing=stored_now, seq=int(current.get(F.box_seq) or 0))
    resolved_status = (
        status
        if status is not None
        else derive_status(finalized, empty_status=cast('RegionStatus', empty_status))
    )
    update: dict[str, Any] = {F.status: resolved_status}
    update.update(boxes_write_fields(finalized, current_src=current, F=F))
    return BoxPassResult(merged=merged, finalized=finalized, update=update, dropped=dropped)


def worker_stamps(
    *,
    profile_name: str | None,
    profile_revision: int | None,
    pack_stamp: str | None,
    vlm_called: bool,
    vlm_endpoint: str | None,
    vlm_model: str | None,
    F: RegionFields | None = None,
) -> dict[str, Any]:
    """The provenance a region write carries: which profile produced it and,
    only when a VLM actually answered this write, the prompt pack and who
    answered (``vlm_endpoint`` / ``vlm_model``, taken from the call itself,
    never from the store at write time). Shared by the bulk writer and the
    test-on-crop preview."""
    F = F or get_region_fields()
    stamps: dict[str, Any] = {}
    if profile_name is not None:
        stamps[F.profile] = profile_name
        stamps[F.profile_revision] = profile_revision
    if vlm_called:
        if pack_stamp is not None:
            stamps['vlm_prompt_pack'] = pack_stamp
        if vlm_endpoint is not None:
            stamps['vlm_endpoint'] = vlm_endpoint
            stamps['vlm_model'] = vlm_model
    return stamps


def merge_region_chain(existing: list[str] | None, new_entries: list[str] | None) -> list[str]:
    """Ordered, de-duplicated union of ``existing`` and ``new_entries`` (``<actor>:<event>``
    entries), capped at :data:`MAX_REGION_CHAIN_ENTRIES`, dropping the oldest."""
    merged = list(dict.fromkeys([*(existing or []), *(new_entries or [])]))
    return merged[-MAX_REGION_CHAIN_ENTRIES:]


def finalize_region_write(
    update: dict[str, Any],
    current: dict[str, Any],
    *,
    trace: Sequence[str],
    stamps: Mapping[str, Any],
    F: RegionFields | None = None,
) -> dict[str, Any]:
    """The guards and bookkeeping a region update carries, in order, against the item as stored
    (``current``). The two test-on-crop previews call it to show the write a pass would make:

    - class fields never land on a locked class (a person's, a validated import's, a held-out
      item's); region fields in the same update still land;
    - an unmatched VLM answer does not keep the class it contradicted;
    - this pass's detector-chain entries merge onto the stored chain;
    - the provenance ``stamps`` (only when something is being written: an update stripped to
      nothing stays nothing).
    """
    F = F or get_region_fields()
    out = dict(update)
    if CLASS_WRITE_FIELDS & out.keys() and class_write_locked(current):
        out = {k: v for k, v in out.items() if k not in CLASS_WRITE_FIELDS}
    if out.get('class_source') == VLM_UNMATCHED_CLASS_SOURCE:
        out.update(unmatched_class_clear(current))
    new_entries = list(trace) or list(out.get(F.detector_chain) or [])
    if new_entries:
        out[F.detector_chain] = merge_region_chain(current.get(F.detector_chain), new_entries)
    if out:
        out.update(stamps)
    return out


__all__ = ['BoxPassResult', 'box_pass_update', 'finalize_region_write', 'worker_stamps']
