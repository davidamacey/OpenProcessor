"""What this server can run on a video: the facts the video choice is checked against.

The rules are pure (:mod:`src.domain.video_choice`); this module reads the state they need and passes it in: which
object detectors a person may name, which of them are installed and detect boxes, their class names, and whether the
models of the other tasks exist. The detectors offered are the detector catalogue
(:mod:`src.services.models.detector_catalogue`), the one list the photo pipeline's ingest profile editor offers too,
with the promotions shared with the bound project included. A model that is not in it is not a choice, whatever is in
the repository.
"""

from __future__ import annotations

from src.domain import model_sets
from src.domain.video_choice import VIDEO_STAGES, VideoFacts, VideoStage
from src.services.core_encoder import install_encoder
from src.services.detection.segmenter_http import first_segmenter_url
from src.services.library.encoder_choice import project_encoder
from src.services.models.detector_catalogue import ModelUnreadableError, detector_catalogue
from src.services.server_settings import store as server_settings_store


async def _stages_off() -> frozenset[VideoStage]:
    """The video stages a turned-off model takes away, under the encoder of the library's vectors."""
    settings = await server_settings_store.current()
    encoder = await project_encoder()
    key = install_encoder().key if encoder is None else encoder.key
    off = model_sets.stages_off(settings.models.turned_off, encoder=key)
    return frozenset(s for s in VIDEO_STAGES if s in off)


async def gather() -> VideoFacts:
    """The facts, read for the bound project. A candidate that is not in the model repository, or has no manifest
    the engine serves, is not installed; one whose manifest says another task is installed but not a detector.

    Raises:
        ModelUnreadableError: a candidate's manifest exists and cannot be read.
        IngestProfileUnresolvedError: the config store has not loaded, so the ingest profile is unknown.
    """
    catalogue = await detector_catalogue(include_shared=True)
    return VideoFacts(
        default_detector=catalogue.default,
        detectors={e.name: e.class_names for e in catalogue.entries},
        not_detect=catalogue.not_detect,
        more_detectors_not_listed=catalogue.more_not_listed,
        # no pose model exists until the photo engine's pose branch is served
        pose_installed=False,
        segmenter_configured=first_segmenter_url() is not None,
        off=await _stages_off(),
    )


# the error `gather` raises, named here because every reader of the facts catches it
__all__ = ['ModelUnreadableError', 'gather']
