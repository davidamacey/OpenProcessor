"""The input contract of Triton's ``ocr_pipeline`` BLS model (PP-OCRv6 detection and recognition)."""

from collections.abc import Callable


OCR_IMAGE_INPUTS = ('ocr_images', 'original_image')


def require_uint8_ocr_inputs(model_name: str, datatype_of: Callable[[str], str]) -> None:
    """Refuse an OCR pipeline model whose image inputs are not UINT8.

    ``datatype_of`` maps an input name to the datatype the loaded model declares. A pipeline
    still declaring FP32 is an installed model repository the upgrade did not replace; there is
    no FP32 fallback, so the operation fails closed with the repair command.

    Raises:
        ValueError: an image input is not ``UINT8``.
    """
    for name in OCR_IMAGE_INPUTS:
        datatype = datatype_of(name)
        if datatype != 'UINT8':
            msg = (
                f"model '{model_name}' declares input '{name}' as {datatype or '<none>'!r}, "
                'but OCR sends UINT8 pixels. The installed model repository is out of date: '
                'run `./openprocessor models repair`.'
            )
            raise ValueError(msg)
