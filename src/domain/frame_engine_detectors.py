"""The model settings objects of the frame engine plan after the main detector: the later
detectors of ``more_detectors``, the detector of the branch ``region``, the key-point model of
the branch ``pose``, the rotated-box model of the branch ``obb`` and the classifier of the branch
``classify_crops``
(:mod:`src.domain.frame_engine_wire` parses them and checks the rules between them; the
classifier's parser is here). Pure rules, standard library only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal

from src.domain.suppression import SuppressionSettings


if TYPE_CHECKING:
    from collections.abc import Callable


#: Detectors in one plan, the main one included (more is the fault ``too_many_detectors``).
MAX_DETECTORS = 8
#: The most classes a ``crop_classify`` object may ask for per crop.
MAX_CLASSIFY_TOP_K = 5


@dataclass(frozen=True)
class ExtraDetectorSpec:
    """A detector after the main one: its own letterbox. Its rows are boxes ready to use, as the main
    detector's. ``embed_classes`` are that detector's own class ids that get a crop vector; ``None``
    means every box it keeps."""

    model: str
    input_size: int
    letterbox_fill: int
    embed_classes: frozenset[int] | None = None
    suppression: SuppressionSettings = field(default_factory=SuppressionSettings)

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            'model': self.model,
            'input_size': self.input_size,
            'letterbox_fill': self.letterbox_fill,
        }
        if self.embed_classes is not None:
            body['embed_classes'] = sorted(self.embed_classes)
        if not self.suppression.is_empty:
            body['suppression'] = self.suppression.to_json()
        return body


@dataclass(frozen=True)
class RegionDetectorSpec:
    """The detector the branch ``region`` runs inside each of the request's ``boxes``."""

    model: str
    input_size: int
    letterbox_fill: int
    confidence_floor: float
    suppression: SuppressionSettings = field(default_factory=SuppressionSettings)

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            'model': self.model,
            'input_size': self.input_size,
            'letterbox_fill': self.letterbox_fill,
            'confidence_floor': self.confidence_floor,
        }
        if not self.suppression.is_empty:
            body['suppression'] = self.suppression.to_json()
        return body


@dataclass(frozen=True)
class _WholeFrameSpec:
    """A model of its own branch over its own letterbox of the whole photo. Two specs of different
    branches are never equal (a dataclass compares its class)."""

    model: str
    input_size: int
    letterbox_fill: int
    suppression: SuppressionSettings = field(default_factory=SuppressionSettings)

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            'model': self.model,
            'input_size': self.input_size,
            'letterbox_fill': self.letterbox_fill,
        }
        if not self.suppression.is_empty:
            body['suppression'] = self.suppression.to_json()
        return body


class PoseSpec(_WholeFrameSpec):
    """The key-point model of the branch ``pose``: rows of a box, a score, a class and the key
    points of that box."""


class ObbSpec(_WholeFrameSpec):
    """The rotated-box model of the branch ``obb``: rows of a rotated box, a score and a class."""


@dataclass(frozen=True)
class CropClassifySpec:
    """The classifier of the branch ``classify_crops``: one ``size`` square per box of the crop list,
    cut as ``crop_recipe`` says, called in chunks of ``batch``; the answer holds the ``top_k`` best
    classes of each box, best first, ties to the lower class number."""

    model: str
    size: int
    batch: int
    crop_recipe: str
    top_k: int

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


_CLASSIFY_INTS: Final = {
    'size': (16, 4096),
    'batch': (1, 1024),
    'top_k': (1, MAX_CLASSIFY_TOP_K),
}
_CLASSIFY_FIELDS: Final = frozenset({'model', 'crop_recipe', *_CLASSIFY_INTS})

ClassifyFault = Literal['bad_field', 'missing_field', 'unknown_field']


def parse_crop_classify(
    raw: Any, recipes: tuple[str, ...], fail: Callable[[ClassifyFault, str], Exception]
) -> CropClassifySpec:
    """``raw`` (the value of ``crop_classify``) as a spec whose recipe is one of ``recipes``. Every
    field is written: a classifier fed another cut or size than the plan names would still answer.

    Raises:
        Exception: ``fail(fault, 'crop_classify[.<field>]')`` for what is not an object of exactly the
            five fields, each inside its bounds.
    """
    name = 'crop_classify'
    if not isinstance(raw, dict):
        raise fail('bad_field', name)
    unknown = sorted(set(raw) - _CLASSIFY_FIELDS)
    if unknown:
        raise fail('unknown_field', f'{name}.{unknown[0]}')

    def need(key: str) -> Any:
        if key not in raw:
            raise fail('missing_field', f'{name}.{key}')
        return raw[key]

    model = need('model')
    if not isinstance(model, str) or not model:
        raise fail('bad_field', f'{name}.model')

    def integer(key: str) -> int:
        value = need(key)
        low, high = _CLASSIFY_INTS[key]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise fail('bad_field', f'{name}.{key}')
        return value

    size, batch = integer('size'), integer('batch')
    recipe = need('crop_recipe')
    if recipe not in recipes:
        raise fail('bad_field', f'{name}.crop_recipe')
    return CropClassifySpec(model, size, batch, recipe, integer('top_k'))
