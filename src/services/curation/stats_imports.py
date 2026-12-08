"""Dataset-import provenance in ``GET /stats/dataset``.

An imported label is validated by the user's own say-so, but it is not a human review:
``validated_by_human`` / ``verified_by_human`` must not count it, and a verifier that is "not
human" must not read as the VLM.
"""

from __future__ import annotations

from src.config.region_source import CANDIDATE_IMPORT


#: The ``verifier`` an import stamps on a region it wrote
#: (``dataset_import.region_labels.region_state_fields``).
IMPORT_VERIFIER = CANDIDATE_IMPORT


def verified_by_vlm(verifier_buckets: dict[str, int], by_human: int) -> int:
    """Verifiers that are neither the human nor an import: an import is not
    the VLM, so it must not read as one."""
    return sum(verifier_buckets.values()) - by_human - verifier_buckets.get(IMPORT_VERIFIER, 0)


__all__ = ['IMPORT_VERIFIER', 'verified_by_vlm']
