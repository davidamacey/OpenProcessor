"""Python client of the OpenProcessor image engine, ``op.vision.v1beta1``.

``pb`` holds the generated messages; :class:`VisionClient` and :class:`AsyncVisionClient` give the
generated stub. ``openprocessor_vision.errors`` reads a refusal, ``openprocessor_vision.pages``
(extra ``pages``) cuts a large page before ``Text`` and ``openprocessor_vision.masks`` (extra
``masks`` for arrays) reads the masks of ``SegmentPrompt``.
"""

from openprocessor_vision._pb import vision_pb2 as pb
from openprocessor_vision.client import AsyncVisionClient, SecretFileError, VisionClient


__all__ = ['AsyncVisionClient', 'SecretFileError', 'VisionClient', 'pb']
