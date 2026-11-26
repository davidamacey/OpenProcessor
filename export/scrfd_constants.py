"""Constants of the SCRFD export: input size, batch cap, paths, download sources and output names."""

from pathlib import Path

from hub_pins import HubFilePin
from trt_build_settings import max_batch


TRITON_MODEL_NAME = 'scrfd_10g_bnkps'
#: The frame engine's build (``--uint8``): uint8 input ``images`` (what the engine sends), the
#: reference's ``(x - 127.5) / 128`` in the graph (InsightFace ``SCRFD`` input_mean / input_std).
UINT8_MODEL_NAME = 'scrfd_10g_bnkps_uint8'
UINT8_INPUT_NAME = 'images'
UINT8_MEAN = (0.5, 0.5, 0.5)
UINT8_STD = (128 / 255, 128 / 255, 128 / 255)
INPUT_SIZE = 640
MAX_BATCH_SIZE = max_batch(TRITON_MODEL_NAME, 64)  # Must match the max profile's max_batch_size

# Paths
ONNX_DIR = Path('/app/pytorch_models') if Path('/app').exists() else Path('pytorch_models')
ONNX_FILENAME = 'scrfd_10g_bnkps.onnx'
OUTPUT_DIR = Path('/app/models') if Path('/app').exists() else Path('models')

# Download sources in priority order: each a commit of the repo (read from the hub on 26 Nov 2026)
# and the file's LFS SHA-256 (the hub tree API's ``lfs.oid`` at that commit). Both mirrors hold the
# same 16,923,827 bytes; the file is also ``det_10g.onnx`` of the buffalo_l pack.
_SCRFD_SHA256 = '5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91'
_SCRFD_BYTES = 16_923_827
DOWNLOAD_PINS = [
    HubFilePin(
        repo_id='LPDoctor/insightface',
        filename='scrfd_10g_bnkps.onnx',
        revision='a681e6c19f1c7277a1962dc6ca5399bcf254c494',
        sha256=_SCRFD_SHA256,
        size_bytes=_SCRFD_BYTES,
    ),
    HubFilePin(
        repo_id='Aitrepreneur/insightface',
        filename='models/antelopev2/scrfd_10g_bnkps.onnx',
        revision='fd887cdef0c73f32251198b8160d6771ac413fc0',
        sha256=_SCRFD_SHA256,
        size_bytes=_SCRFD_BYTES,
    ),
]

# FPN configuration for SCRFD-10G
FPN_STRIDES = [8, 16, 32]
NUM_ANCHORS = 2

# Expected output tensor names
SCORE_NAMES = [f'score_{s}' for s in FPN_STRIDES]
BBOX_NAMES = [f'bbox_{s}' for s in FPN_STRIDES]
KPS_NAMES = [f'kps_{s}' for s in FPN_STRIDES]
ALL_OUTPUT_NAMES = SCORE_NAMES + BBOX_NAMES + KPS_NAMES
