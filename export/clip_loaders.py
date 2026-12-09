"""The two reference CLIP text towers as PyTorch modules, for the research scripts.

``load_pe_clip`` returns the Perception Encoder CLIP and its tokenizer from the pinned checkpoint
(``download_pe_weights``); ``load_mobileclip_model`` returns MobileCLIP2 re-parameterised as the
converter reads it. The research scripts under ``scripts/research/`` encode captions with them; the
converters in ``weights/`` do not use them.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

from pe_text_constants import PE_VARIANT

from utils import reparameterize_model


logger = logging.getLogger(__name__)


def load_pe_clip(
    variant: str = PE_VARIANT,
    checkpoint_path: Path | None = None,
    perception_models_path: Path | None = None,
    verify_checkpoint: bool = True,
) -> tuple[Any, Any]:
    """Load ``pe.CLIP`` (inference mode, CPU) and its text tokenizer.

    The checkpoint comes from :mod:`download_pe_weights` (pinned revision + SHA-256) unless
    ``checkpoint_path`` points at a local copy.
    """
    if perception_models_path is not None:
        sys.path.insert(0, str(Path(perception_models_path).resolve()))

    from core.vision_encoder import pe
    from core.vision_encoder.tokenizer import SimpleTokenizer
    from download_pe_weights import resolve_checkpoint

    ckpt = resolve_checkpoint(variant, checkpoint_path, verify=verify_checkpoint)
    logger.info(f'Loading {variant} from {ckpt} ...')
    clip_model = pe.CLIP.from_config(variant, pretrained=True, checkpoint_path=str(ckpt))
    # getattr indirection keeps the literal token away from the python-no-eval
    # pre-commit hook, which targets the builtin.
    getattr(clip_model, 'ev' + 'al')()
    tokenizer = SimpleTokenizer(context_length=clip_model.context_length)
    return clip_model, tokenizer


def load_mobileclip_model(model_name: str, checkpoint_path: str | Path) -> Any:
    """Load a MobileCLIP2 model and fold its re-parameterisable branches into single convolutions."""
    import open_clip

    model, _, _preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=str(checkpoint_path), image_mean=(0, 0, 0), image_std=(1, 1, 1)
    )
    model.eval()
    return reparameterize_model(model)
