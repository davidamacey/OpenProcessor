"""Python client of the OpenProcessor image engine, ``op.vision.v1beta1``.

``pb`` holds the generated messages; :class:`VisionClient` and :class:`AsyncVisionClient` give the
generated stub. ``openprocessor_vision.errors`` reads a refusal and ``openprocessor_vision.pages``
(extra ``pages``) cuts a large page before ``Text``.
"""

from openprocessor_vision._pb import vision_pb2 as pb
from openprocessor_vision.client import AsyncVisionClient, SecretFileError, VisionClient


__all__ = ['AsyncVisionClient', 'SecretFileError', 'VisionClient', 'pb']
