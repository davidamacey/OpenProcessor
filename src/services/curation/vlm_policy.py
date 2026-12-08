"""The per-project VLM scope policy: which crops the VLM class writers may label.

Distinct from the ingest policy (which governs what ingest stores and embeds):
this one limits the continuous ``curation-vlm-worker``. An explicit request
(an assist run, an auto-label run, a single-crop label) is never limited by its scope: an
auto-label run takes the ``vlm_scope`` it was started with, else the whole project, and uses only
this policy's budget, sample and knobs.

Scopes:

* ``off`` (default): no automated VLM class writes. Switching a VLM on labels nothing by itself;
  labeling starts when a person picks a scope here or starts an explicit run.
* ``all``: every eligible crop.
* ``uncertain``: only crops whose detector confidence is below ``conf_max`` or
  was not recorded.
* ``representatives``: the ``per_cluster`` crops nearest each cluster centre, plus
  every unassigned crop.

``max_crops_per_day`` (0 = unlimited) caps VLM class attempts per UTC day and
``sample_frac`` (0..1] keeps a stable hash-selected fraction of the crops.
``region_verify`` is not a crop scope: it picks how the region worker verifies boxes
(``vlm`` or ``none``), independent of the class-labelling scope above.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


VlmScope = Literal['all', 'uncertain', 'representatives', 'off']
RegionVerify = Literal['vlm', 'none']


class VlmPolicyBody(BaseModel):
    model_config = ConfigDict(extra='forbid')

    scope: VlmScope = 'off'
    conf_max: float = Field(default=0.80, ge=0.0, le=1.0)
    per_cluster: int = Field(default=5, ge=1, le=100)
    max_crops_per_day: int = Field(default=0, ge=0)
    sample_frac: float = Field(default=1.0, gt=0.0, le=1.0)
    region_verify: RegionVerify = Field(
        default='vlm',
        description='How the region worker verifies proposed boxes: `vlm` (with the '
        "project's VLM when it has one) or `none` (accepted without a VLM).",
    )


class VlmPolicy(VlmPolicyBody):
    revision: int = 0
