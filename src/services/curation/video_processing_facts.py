"""What this server can run on a video: the facts the video choice is checked against.

The rules are pure (:mod:`src.domain.video_choice`); this module reads the state they need and passes it in: which
object detectors a person may name, which of them are installed and detect boxes, their class names, and whether the
models of the other tasks exist. The detectors offered are the deployment's default (``OP_VIDEO_OBJECT_MODEL``), the
default photo detector (``YOLO_MODEL``) and the detectors of the bound project's ingest profile, at most
:data:`MAX_VIDEO_DETECTORS`. A model that is not offered is not a choice, whatever is in the repository.
"""

from __future__ import annotations

from typing import Final

from src.config.settings import TritonModelConfig
from src.config.video_engine import video_object_model
from src.domain.video_choice import VideoFacts
from src.services.curation.ingest_detector import project_ingest_profiles
from src.services.detection.segmenter_http import first_segmenter_url
from src.services.models.suppression import ModelHeadError, head_of
from src.utils.class_names import get_class_names


MAX_VIDEO_DETECTORS: Final = 8
"""The most detectors a video may name (the engine loads no more at a time)."""

_NOT_INSTALLED: Final = frozenset({'model_not_found', 'model_not_native'})


def candidate_detectors() -> tuple[str, ...]:
    """The detector models a person may name, the server default first, without repeats.

    Raises:
        IngestProfileUnresolvedError: the config store has not loaded, so the ingest profile is unknown.
    """
    profiles = project_ingest_profiles().detectors
    names = (
        video_object_model(),
        TritonModelConfig.YOLO_MODEL,
        *(p.detector_model for p in profiles if p.detector_model),
    )
    return tuple(dict.fromkeys(names))[:MAX_VIDEO_DETECTORS]


async def gather() -> VideoFacts:
    """The facts, read for the bound project. A candidate that is not in the model repository, or has no manifest
    the engine serves, is not installed; one whose manifest says another task is installed but not a detector."""
    detectors: dict[str, tuple[str, ...]] = {}
    not_detect: set[str] = set()
    for name in candidate_detectors():
        try:
            await head_of(name)
        except ModelHeadError as err:
            if err.code not in _NOT_INSTALLED:
                not_detect.add(name)
        except ValueError:
            continue  # not a model name
        else:
            detectors[name] = tuple(v for _, v in sorted(get_class_names(name).items()))
    return VideoFacts(
        default_detector=video_object_model(),
        detectors=detectors,
        not_detect=frozenset(not_detect),
        # no pose model exists until the photo engine's pose branch is served
        pose_installed=False,
        segmenter_configured=first_segmenter_url() is not None,
    )
