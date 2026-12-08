"""The wire item's provenance keys, read from a record's provenance rows
(:mod:`src.db.repos.item_provenance`): which model, prompt pack and endpoint answered, what labelled
the class, the open-vocabulary set that found the object, the audit draw and the serving cluster.

Each function returns the keys it owns, all present and ``None`` when the record holds no such row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.region_state import NO_PROFILE_ANALYSER


if TYPE_CHECKING:
    from src.db.repos.item_provenance import AnalyserRecord
    from src.db.repos.item_records import ItemRecord, OpinionRecord


def _analyser(record: ItemRecord, analyser_id: int | None) -> AnalyserRecord | None:
    return None if analyser_id is None else record.provenance.analysers.get(analyser_id)


def _opinion(record: ItemRecord, source: str | None) -> OpinionRecord | None:
    return next((o for o in record.opinions if o.source == source), None)


def class_provenance(record: ItemRecord) -> dict[str, Any]:
    """``class_detector``, ``class_detector_version`` and ``class_labeler``: the profile and labeler
    a person's or an import's ``class_set`` claim carries, else the analyser of the machine opinion
    that decided the class (its name and version; a machine labels with its own name)."""
    s = record.state
    claim = record.provenance.class_claim
    if s.class_claim_id is not None and claim is not None:
        return {
            'class_detector': claim.detector,
            'class_detector_version': claim.detector_version,
            'class_labeler': claim.labeler,
        }
    opinion = _opinion(record, s.class_opinion_source)
    analyser = _analyser(record, opinion.analyser_id) if opinion else None
    if analyser is None:
        return {'class_detector': None, 'class_detector_version': None, 'class_labeler': None}
    return {
        'class_detector': analyser.name,
        'class_detector_version': analyser.version,
        'class_labeler': analyser.name,
    }


def class_labeled_at(record: ItemRecord) -> str | None:
    """When the class was set: the time of the person's or import's claim (the folded state holds
    it), else the time the machine opinion that decided the class was made."""
    s = record.state
    if s.class_labeled_at is not None:
        return str(s.class_labeled_at.isoformat())
    opinion = _opinion(record, s.class_opinion_source)
    if opinion is None or record.class_name is None:
        return None
    return str(opinion.created_at.isoformat())


def import_provenance(record: ItemRecord) -> dict[str, Any]:
    """``imported_at`` (when the earliest import that names the item ran) and
    ``import_standalone_region`` (an import drew the item with no parent item)."""
    at = record.provenance.imported_at
    return {
        'imported_at': None if at is None else at.isoformat(),
        'import_standalone_region': record.provenance.standalone_region,
    }


def vlm_provenance(record: ItemRecord) -> dict[str, Any]:
    """``vlm_model``, ``vlm_prompt_pack`` and ``vlm_endpoint`` of the item's VLM answer: the answering
    analyser's name and the configuration it was made with."""
    opinion = _opinion(record, 'vlm')
    analyser = _analyser(record, opinion.analyser_id) if opinion else None
    config = analyser.config_ref if analyser else {}
    return {
        'vlm_model': analyser.name if analyser else None,
        'vlm_prompt_pack': config.get('prompt_pack'),
        'vlm_endpoint': config.get('vlm_endpoint'),
    }


def assist_provenance(record: ItemRecord) -> dict[str, Any]:
    """The run fields of the assist block that no assist column holds: the analyser's model name and
    the endpoint and prompt pack it ran with."""
    analyser = _analyser(record, record.assist.analyser_id if record.assist else None)
    config = analyser.config_ref if analyser else {}
    return {
        'vlm_endpoint': config.get('vlm_endpoint'),
        'vlm_model': analyser.name if analyser else None,
        'prompt_pack': config.get('prompt_pack'),
        'prompt_pack_revision': config.get('prompt_pack_revision'),
    }


def open_vocab_provenance(record: ItemRecord) -> dict[str, Any]:
    """``open_vocab_set`` and ``open_vocab_revision``: the set and revision whose run found the
    object (the open-vocabulary analyser is named by the set, versioned by the revision)."""
    detection = next((d for d in record.detections if d.prompt is not None), None)
    analyser = _analyser(record, detection.analyser_id if detection else None)
    if analyser is None or analyser.kind != 'open_vocab':
        return {'open_vocab_set': None, 'open_vocab_revision': None}
    revision = int(analyser.version) if analyser.version.isdigit() else None
    return {'open_vocab_set': analyser.name, 'open_vocab_revision': revision}


def score_provenance(record: ItemRecord) -> dict[str, Any]:
    """``probe_model_version`` (the probe analyser's version), and the mistakenness scorer's name and
    version (``mistakenness_method`` and ``mistakenness_version``, shown as ``method@version``)."""
    probe = _analyser(record, record.probe.analyser_id if record.probe else None)
    score = next((sc for sc in record.scores if sc.kind == 'mistakenness'), None)
    scorer = _analyser(record, score.analyser_id if score else None)
    return {
        'probe_model_version': probe.version if probe else None,
        'mistakenness_method': scorer.name if scorer else None,
        'mistakenness_version': scorer.version if scorer else None,
    }


def audit_provenance(record: ItemRecord) -> dict[str, Any]:
    """The audit keys: the draw's batch, time and machine label, and the class a person gave once
    the audit has its verdict (the item's class then is that person's)."""
    draw = record.provenance.audit_draw
    return {
        'audit_batch_id': draw.batch_id if draw else None,
        'audit_sampled_at': draw.sampled_at.isoformat() if draw else None,
        'audit_label_name': draw.label_name if draw else None,
        'audit_label_source': draw.label_source if draw else None,
        'audit_human_name': record.class_name if record.state.audit_outcome else None,
    }


def cluster_ref(record: ItemRecord) -> dict[str, Any] | None:
    """The served cluster (``ClusterRef``): the serving partition's placement of the item."""
    placed = record.provenance.cluster
    if placed is None:
        return None
    return {
        'uid': None if placed.cluster_uid is None else str(placed.cluster_uid),
        'partition_id': str(placed.partition_id),
        'state': placed.state,
        'score': placed.score,
        'margin': placed.margin,
        'display_no': placed.display_no,
    }


def proposal_chain(record: ItemRecord) -> list[str]:
    """``proposal_chain``: the ``note`` of each ``proposal`` row of the item, oldest first, with a
    repeat of the same note shown once."""
    notes = (
        n.body.get('note')
        for n in record.notes
        if n.kind == 'proposal' and isinstance(n.body, dict)
    )
    return list(dict.fromkeys(str(note) for note in notes if note))


def region_profile_provenance(record: ItemRecord) -> dict[str, Any]:
    """``region_profile`` and ``region_profile_revision``: the profile whose region stage produced
    the item's result (the stage's analyser is named by the profile and versioned by its revision;
    a stage that ran under no profile has neither)."""
    result = record.region_result
    analyser = _analyser(record, result.analyser_id if result else None)
    if analyser is None or analyser.name == NO_PROFILE_ANALYSER:
        return {'region_profile': None, 'region_profile_revision': None}
    revision = int(analyser.version) if analyser.version.isdigit() else None
    return {'region_profile': analyser.name, 'region_profile_revision': revision}
