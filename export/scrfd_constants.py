"""Constants of the SCRFD source: input size, the pixel normalisation, download sources and output names."""

from hub_pins import HubFilePin
from source_fetch import SourceFile


#: The reference's ``(x - 127.5) / 128`` on the uint8 input the engine sends (InsightFace ``SCRFD`` input_mean / input_std).
UINT8_MEAN = (0.5, 0.5, 0.5)
UINT8_STD = (128 / 255, 128 / 255, 128 / 255)
INPUT_SIZE = 640

# Paths
ONNX_FILENAME = 'scrfd_10g_bnkps.onnx'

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

#: The file the pins name, for ``source_fetch.fetch`` (the mirrors are tried in order).
SOURCE = SourceFile.from_pins(ONNX_FILENAME, *DOWNLOAD_PINS)

# FPN configuration for SCRFD-10G
FPN_STRIDES = [8, 16, 32]
NUM_ANCHORS = 2

# Expected output tensor names
SCORE_NAMES = [f'score_{s}' for s in FPN_STRIDES]
BBOX_NAMES = [f'bbox_{s}' for s in FPN_STRIDES]
