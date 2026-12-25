"""``class_source`` values derived from the configured ingest profiles.

Ingest stamps items from :mod:`src.config.ingest_profiles`:

* primary, non-assigning (``assigns_class`` false): ``{primary}_proposal``
* primary, assigning, below its floor: ``{primary}_low_conf``
* primary, assigning, confident: ``{primary}_model``
* every later detector, whatever its output: ``{secondary}_proposal`` while the profile
  assigns no class, ``{secondary}_model`` or ``{secondary}_low_conf`` when it does
* the classifier of the stage ``classify``, when its name is one of the project's classes:
  ``{classify model}_model``

Consumers that ask "did a classifier label this?" or "is this still an
unlabeled proposal?" read these helpers instead of hardcoding one
deployment's detector names.
"""

from __future__ import annotations

from typing import Final

from src.config.ingest_profiles import ingest_primary_name, ingest_secondary_name
from src.config.settings import ServedModels


# Non-ingest writers these sets fold in (unchanged literals: they name the
# writer, not a configured detector).
VLM_CLASS_SOURCE = 'vlm'
HUMAN_CLASS_SOURCE = 'human'
# Every classifier-written source is ``{profile}{CLASSIFIER_SOURCE_SUFFIX}``
# by construction, so a per-item reader can recognise one without
# re-reading the profiles from the environment.
CLASSIFIER_SOURCE_SUFFIX = '_model'
# The classifier confidence at and above which its class is taken as it stands: by default the VLM stages do not read
# such an item again (``classifier_confidence_skip_vlm``), and an answer of the ``classify`` stage under it is only a
# suggestion, never a class.
CLASSIFIER_CONFIDENT_MIN: Final = 0.80
# ItemDoc's default before any detector stamps a source.
DEFAULT_PROPOSAL_CLASS_SOURCE = 'unlabeled_proposal'
# Items the open-vocabulary SAM 3 pass writes: machine output named by the
# prompt that found it, awaiting a human or VLM decision (never locked).
OPEN_VOCAB_CLASS_SOURCE = 'open_vocab_proposal'
# An open-vocabulary hit whose target NAMES a class: the class is the user's
# word for what the prompt finds, so the VLM never relabels it (its answer
# is the fold's name-only suggestion: ``fold_class.machine_class``).
OPEN_VOCAB_TARGET_CLASS_SOURCE = 'open_vocab_target'
# A class carried from VLM-sampled members to the rest of their cluster node by
# the auto-label loop (or an explicit apply asking for the same kind): machine
# output, never validated, so it stays reviewable and out of the export.
PROPAGATED_CLASS_SOURCE = 'assist_propagated'
# The class the primary detector itself named for a box, written as a machine label: the item
# has a class (so it shows in "check machine labels"), but the label is only a guess, so the
# source is NOT in ``confident_class_sources`` and the item stays in the clustering pool and
# open to the VLM.
DETECTOR_CLASS_SOURCE = 'detector'
# Label import's default (callers may pass their own).
LABEL_IMPORT_CLASS_SOURCE = 'external_label'
# ``label_source`` of a machine label a person bulk-accepted (``POST /label_ops/accept_machine``):
# the class_source is ``human``, so the lock rule protects it like any human label, and the source
# says it was accepted in bulk rather than looked at one by one.
HUMAN_BULK_ACCEPT_LABEL_SOURCE = 'human_bulk_accept'


def unlabeled_proposal_class_sources() -> frozenset[str]:
    """Sources of items no one has decided a class for yet: what the ingest
    detectors left without a class, and the open-vocabulary pass's hits."""
    name = ingest_primary_name()
    later = ingest_secondary_name()
    return frozenset(
        {
            f'{name}_proposal',
            f'{name}_low_conf',
            f'{later}_proposal',
            f'{later}_low_conf',
            OPEN_VOCAB_CLASS_SOURCE,
        }
    )


def classifier_class_sources() -> frozenset[str]:
    """Sources written by a classifier at ingest: the secondary's and the
    primary's ``_model`` source, and the ``classify`` stage's model's. The
    secondary's and the stage's are always listed: any project can run one,
    and neither name depends on the project."""
    sources: set[str] = {f'{ingest_secondary_name()}{CLASSIFIER_SOURCE_SUFFIX}'}
    # The primary writes ``_model`` when it assigns classes, and also for a
    # project whose ingest policy resolves classes by name; the suffix is
    # reserved for that, so the source is always a classifier one.
    sources.add(f'{ingest_primary_name()}{CLASSIFIER_SOURCE_SUFFIX}')
    sources.add(f'{ServedModels.CLASSIFY_MODEL}{CLASSIFIER_SOURCE_SUFFIX}')
    return frozenset(sources)


def is_classifier_class_source(source: object) -> bool:
    """True for a value :func:`classifier_class_sources` can produce, without
    reading the profile env (cheap enough to call per served item)."""
    return isinstance(source, str) and source.endswith(CLASSIFIER_SOURCE_SUFFIX)


def confident_class_sources() -> tuple[str, ...]:
    """Classifier + VLM + human + imported-label + propagated sources: labels trusted
    enough to keep an item out of the residual clustering pool. Sorted
    for stable queries."""
    return tuple(
        sorted(
            classifier_class_sources()
            | {
                VLM_CLASS_SOURCE,
                HUMAN_CLASS_SOURCE,
                LABEL_IMPORT_CLASS_SOURCE,
                PROPAGATED_CLASS_SOURCE,
            }
        )
    )


__all__ = [
    'CLASSIFIER_SOURCE_SUFFIX',
    'DEFAULT_PROPOSAL_CLASS_SOURCE',
    'DETECTOR_CLASS_SOURCE',
    'HUMAN_BULK_ACCEPT_LABEL_SOURCE',
    'HUMAN_CLASS_SOURCE',
    'LABEL_IMPORT_CLASS_SOURCE',
    'OPEN_VOCAB_CLASS_SOURCE',
    'OPEN_VOCAB_TARGET_CLASS_SOURCE',
    'PROPAGATED_CLASS_SOURCE',
    'VLM_CLASS_SOURCE',
    'classifier_class_sources',
    'confident_class_sources',
    'is_classifier_class_source',
    'unlabeled_proposal_class_sources',
]
