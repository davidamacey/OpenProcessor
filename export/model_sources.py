"""What an install converts, and from whom: every default model of the repository, from the publisher's file.

OpenProcessor republishes no weights. A recipe names the repository models it serves, the publisher's
files (each pinned by SHA-256, ``source_fetch.py``) and the converter that turns them into the verified
pair (``weights/<family>.py``, ``python -m weights.<family> convert``). The first source of a recipe is the
checkpoint whose SHA-256 the converter writes into ``model.json``; an install skips a model whose pair
records that digest (``install_weights.py``).

Models that share one conversion share a recipe: the pair is converted once and each repository model gets
the same weights under its own name (the frame and crop encoders of PE-Core hold one checkpoint at two
buckets; the uint8 face models read the weights of the FP32 ones).

The PE-Core variants beside the default L14 encoders (the L14 crop encoder at 168 and 112, and the B16, S16 and
T16 towers) are opt-in: no install group names them, so they are built only by ``install_weights.py <model>``.

One model has no public source: the plate detector (``plate_detector``) is the project's own and is
not published. Its recipe reads a detector the user supplies, ``<source dir>/plate_detector/
plate_detector.pt`` (or ``.onnx``), a single-class Ultralytics detector; without one the model is
not installed and plate finding stays off (``system_capabilities.plate_text_status_of``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import download_pe_weights
import plate_reader_source
import scrfd_constants
from hub_pins import HubFilePin
from source_fetch import SourceFile
from weights import face_landmarker


SUPPLIED_DETECTOR = 'plate_detector'
SUPPLIED_DETECTOR_FILES = ('plate_detector.pt', 'plate_detector.onnx')

_ULTRALYTICS_ASSETS = 'https://github.com/ultralytics/assets/releases/download'
YOLO11S = SourceFile(
    'yolo11s.pt',
    (f'{_ULTRALYTICS_ASSETS}/v8.3.0/yolo11s.pt',),
    '85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5',
    19_313_732,
)
YOLO26S = SourceFile(
    'yolo26s.pt',
    (f'{_ULTRALYTICS_ASSETS}/v8.4.0/yolo26s.pt',),
    '646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b',
    20_422_725,
)
# The pose model of the photo engine's `pose` branch: Ultralytics' YOLO26 small pose checkpoint, 17 COCO key
# points (`kpt_shape` [17, 3]), from the same assets release as `yolo26s.pt`.
YOLO26S_POSE = SourceFile(
    'yolo26s-pose.pt',
    (f'{_ULTRALYTICS_ASSETS}/v8.4.0/yolo26s-pose.pt',),
    'a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646',
    24_151_790,
)
SCRFD = scrfd_constants.SOURCE
ARCFACE = SourceFile.from_pins(
    'arcface_w600k_r50.onnx',
    HubFilePin(
        repo_id='facefusion/models-3.0.0',
        filename='arcface_w600k_r50.onnx',
        revision='728b9659bd9691bf32cbf7f61af478d94b7ba81e',
        sha256='f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1',
        size_bytes=174_388_474,
    ),
)
# PP-OCRv6 medium: PaddlePaddle's own ONNX repos on the Hub (Apache-2.0), exported by PaddleOCR itself.
_PPOCR_DET_REPO = 'PaddlePaddle/PP-OCRv6_medium_det_onnx'
_PPOCR_REC_REPO = 'PaddlePaddle/PP-OCRv6_medium_rec_onnx'
_PPOCR_REC_REVISION = '50c7eacafc52fa7bcf4194e8cd08e46f8558504b'
PPOCR_DET = SourceFile.from_pins(
    'ppocrv6_det_medium.onnx',
    HubFilePin(
        _PPOCR_DET_REPO,
        'inference.onnx',
        '61323801669c338b7891481ec7bac61ce31b576a',
        'eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1',
        62_032_837,
    ),
)
PPOCR_REC = SourceFile.from_pins(
    'ppocrv6_rec_medium.onnx',
    HubFilePin(
        _PPOCR_REC_REPO,
        'inference.onnx',
        _PPOCR_REC_REVISION,
        '9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba',
        76_554_979,
    ),
)
# The recogniser's own character dictionary; the converter refuses a recogniser whose characters differ.
PPOCR_REC_DICTIONARY = SourceFile.from_pins(
    'ppocrv6_rec_medium.inference.yml',
    HubFilePin(
        _PPOCR_REC_REPO,
        'inference.yml',
        _PPOCR_REC_REVISION,
        '991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129',
        150_580,
    ),
)
PE_CORE = SourceFile.from_pins('PE-Core-L14-336.pt', download_pe_weights.PINS['PE-Core-L14-336'])
# The light PE-Core variants (Meta, Apache-2.0): each its own embedding space, opt-in (plan 14, TK6a).
PE_B16 = 'PE-Core-B16-224'
PE_S16 = 'PE-Core-S16-384'
PE_T16 = 'PE-Core-T16-384'
PE_VARIANT_SOURCES: dict[str, SourceFile] = {
    variant: SourceFile.from_pins(
        download_pe_weights.PINS[variant].filename, download_pe_weights.PINS[variant]
    )
    for variant in (PE_B16, PE_S16, PE_T16)
}
# Apple's own checkpoint (``apple/MobileCLIP2-S2``, licence apple-amlr), the file ml-mobileclip's
# ``mobileclip`` package reads. NOT the OpenCLIP repackaging of the same weights (``timm/MobileCLIP2-S2-OpenCLIP``).
MOBILECLIP2_S2 = SourceFile.from_pins(
    'mobileclip2_s2.pt',
    HubFilePin(
        repo_id='apple/MobileCLIP2-S2',
        filename='mobileclip2_s2.pt',
        revision='72424e7025436db18f15c3eff6ee8c7c15ad4481',
        sha256='37c2d839a856491f2fcc82c40dc28672dbd0907235b4cd4c38dfff6457f0c09f',
        size_bytes=398_071_149,
    ),
)
# Google's MediaPipe Face Landmarker bundle (Apache-2.0 model cards), from Google's own storage at its versioned
# path; the converter holds the pins and reads FaceMesh V2 and Blendshape V2 from it (plan 17, CQ3).
FACE_LANDMARKER = SourceFile(
    face_landmarker.BUNDLE,
    (face_landmarker.BUNDLE_URL,),
    face_landmarker.BUNDLE_SHA256,
    face_landmarker.BUNDLE_BYTES,
)
LINE_READER = SourceFile(
    plate_reader_source.ONNX_FILE,
    (f'{plate_reader_source.SOURCE_BASE}/{plate_reader_source.ONNX_FILE}',),
    plate_reader_source.SOURCE_FILES[plate_reader_source.ONNX_FILE],
)
LINE_READER_CONFIG = SourceFile(
    plate_reader_source.CONFIG_FILE,
    (f'{plate_reader_source.SOURCE_BASE}/{plate_reader_source.CONFIG_FILE}',),
    plate_reader_source.SOURCE_FILES[plate_reader_source.CONFIG_FILE],
)

#: ``(source paths by name, out folder, model name) -> converter arguments`` after ``python -m``.
Command = Callable[[dict[str, Path], Path, str], list[str]]


@dataclass(frozen=True)
class Recipe:
    """One conversion and the repository models it serves.

    Attributes:
        models: Repository names; the first is what the converter names the pair, the others get a copy.
        sources: The publisher's files; the first is the checkpoint recorded in ``model.json``. Empty for a
            model whose file the user supplies (``supplied``).
        command: Builds the converter's arguments from where the sources are, the output folder and a name.
        supplied: Candidate file names under ``<source dir>/<model>/`` for a model with no public source.
    """

    models: tuple[str, ...]
    sources: tuple[SourceFile, ...]
    command: Command
    supplied: tuple[str, ...] = ()


def _convert(family: str, *lead: str, extras: tuple[str, ...] = ()) -> Command:
    """``weights.<family> convert <lead> <primary source> --out OUT --name NAME --source-url URL ...``."""

    def build(paths: dict[str, Path], out: Path, name: str) -> list[str]:
        source = next(iter(paths.values()))
        args = [
            'weights.' + family,
            'convert',
            *lead,
            str(source),
            '--out',
            str(out),
            '--name',
            name,
        ]
        return [*args, *extras]

    return build


def _with_url(command: Command, url: str | None) -> Command:
    """``command`` with the primary source's publisher URL recorded in ``model.json``."""
    if url is None:
        return command

    def build(paths: dict[str, Path], out: Path, name: str) -> list[str]:
        return [*command(paths, out, name), '--source-url', url]

    return build


def _pe_variant(family: str, variant: str, buckets: tuple[int, ...] | None = None) -> Command:
    """``weights.<family> convert`` of the pinned checkpoint of ``variant``, at ``buckets`` when given (the sizes
    the repository models of the recipe serve; the converter's default is the pretrain size and 224)."""
    source = PE_CORE if variant == 'PE-Core-L14-336' else PE_VARIANT_SOURCES[variant]
    extras: tuple[str, ...] = ('--variant', variant)
    if buckets is not None:
        extras += ('--buckets', ','.join(str(b) for b in buckets))
    return _with_url(_convert(family, extras=extras), source.urls[0])


def _rec_command(paths: dict[str, Path], out: Path, name: str) -> list[str]:
    base = _with_url(_convert('ppocr', 'rec'), PPOCR_REC.urls[0])(paths, out, name)
    return [*base, '--dictionary', str(paths[PPOCR_REC_DICTIONARY.name])]


def _line_reader_command(paths: dict[str, Path], out: Path, name: str) -> list[str]:
    base = _with_url(_convert('plate_reader'), LINE_READER.urls[0])(paths, out, name)
    return [*base, '--config', str(paths[LINE_READER_CONFIG.name])]


def _recipes() -> tuple[Recipe, ...]:
    def yolo(source: SourceFile) -> Command:
        return _with_url(_convert('yolo'), source.urls[0])

    def onnx(family: str, source: SourceFile, *lead: str) -> Command:
        return _with_url(_convert(family, *lead), source.urls[0])

    return (
        Recipe(('yolov11_small_trt_end2end',), (YOLO11S,), yolo(YOLO11S)),
        Recipe(('yolo26_small_trt',), (YOLO26S,), yolo(YOLO26S)),
        Recipe(('yolo26_small_pose',), (YOLO26S_POSE,), yolo(YOLO26S_POSE)),
        Recipe(('scrfd_10g_bnkps_uint8', 'scrfd_10g_bnkps'), (SCRFD,), onnx('scrfd', SCRFD)),
        Recipe(
            ('arcface_w600k_r50_uint8', 'arcface_w600k_r50'), (ARCFACE,), onnx('arcface', ARCFACE)
        ),
        Recipe(('paddleocr_det_trt_uint8',), (PPOCR_DET,), onnx('ppocr', PPOCR_DET, 'det')),
        Recipe(('paddleocr_rec_trt_uint8',), (PPOCR_REC, PPOCR_REC_DICTIONARY), _rec_command),
        Recipe(('pe_image_encoder', 'pe_crop_encoder'), (PE_CORE,), onnx('pe', PE_CORE)),
        Recipe(('pe_text_encoder',), (PE_CORE,), onnx('pe_text', PE_CORE)),
        # The L14 crop encoder at smaller squares (fewer tokens): sibling models over the same weights, one config
        # each, as pe_image_encoder and pe_crop_encoder are. 168 is the whole-patch size nearest the plan's 160.
        Recipe(
            ('pe_crop_encoder_168', 'pe_crop_encoder_112'),
            (PE_CORE,),
            _pe_variant('pe', 'PE-Core-L14-336', (168, 112)),
        ),
        Recipe(
            ('pe_b16_crop_encoder',),
            (PE_VARIANT_SOURCES[PE_B16],),
            _pe_variant('pe', PE_B16, (224,)),
        ),
        Recipe(
            ('pe_b16_text_encoder',),
            (PE_VARIANT_SOURCES[PE_B16],),
            _pe_variant('pe_text', PE_B16),
        ),
        Recipe(
            ('pe_s16_crop_encoder',),
            (PE_VARIANT_SOURCES[PE_S16],),
            _pe_variant('pe', PE_S16, (384, 256, 224)),
        ),
        Recipe(
            ('pe_t16_crop_encoder',),
            (PE_VARIANT_SOURCES[PE_T16],),
            _pe_variant('pe', PE_T16, (384, 256, 224)),
        ),
        Recipe(
            ('mobileclip2_s2_image_encoder',),
            (MOBILECLIP2_S2,),
            onnx('mobileclip', MOBILECLIP2_S2, 'image'),
        ),
        Recipe(
            ('mobileclip2_s2_text_encoder',),
            (MOBILECLIP2_S2,),
            onnx('mobileclip', MOBILECLIP2_S2, 'text'),
        ),
        Recipe(('plate_reader',), (LINE_READER, LINE_READER_CONFIG), _line_reader_command),
        # The face landmarker's models (the expression scores of the photo engine): the faces group installs them.
        Recipe(
            ('facemesh_v2',),
            (FACE_LANDMARKER,),
            onnx('face_landmarker', FACE_LANDMARKER, 'landmarker'),
        ),
        Recipe(
            ('blendshape_v2',),
            (FACE_LANDMARKER,),
            onnx('face_landmarker', FACE_LANDMARKER, 'blendshapes'),
        ),
        Recipe(
            (SUPPLIED_DETECTOR,),
            (),
            _convert('yolo', extras=('--source-url', 'supplied-by-the-user')),
            supplied=SUPPLIED_DETECTOR_FILES,
        ),
    )


RECIPES: tuple[Recipe, ...] = _recipes()


def recipe_of(model: str) -> Recipe | None:
    """The recipe that serves repository model ``model``; ``None`` for a name no recipe knows."""
    return next((r for r in RECIPES if model in r.models), None)
