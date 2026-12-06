"""The public HDR samples of the chapter 17 ``hdr`` row, each with its checksum and the ``hdr_kind`` it must read as (lane EK17).

Every file is public and is fetched by the kit into its own work folder, never committed. The fetch names the project
and its address in the User-Agent (``src.utils.http_download.USER_AGENT``), which Wikimedia's policy asks of automated
clients (https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_User-Agent_Policy): a client without a
contact was answered 429 on the Commons files. ``--hdr-dir`` keeps the folder between runs, and a file already there
with the pinned bytes is never fetched again. A file's SHA-256 is checked
before it is written and again before the row uploads it, so a changed or swapped download is refused, never scored.
The expected kind of each file follows the reader's rule of chapter 17 INTERFACE section 6 and the change note of
1 December (RN17's note, part B section 14, ``docs/research/phone_stack_note.md``): ``gain_map`` first (an Ultra HDR,
Adobe or Apple gain map, ISO 21496-1 in a JPEG APP2 or a ``tmap`` brand), then ``pq``, then ``hlg``, then ``none``;
a file that carries a PQ base and a gain map reads ``gain_map``. No sample of HLG-only or of an Apple HEIC with a gain
map was found public (RN17's note), so neither is in the set; the ``hlg`` and Apple HEIC cases wait for one.

Sources and licences (each file page or repository states them; nothing private is used):

* libavif ``tests/data`` (``tests/data/README.md``: "same as libavif", BSD-2-Clause), pinned at ``LIBAVIF_COMMIT``.
* libultrahdr ``tests/data`` (``LICENSE`` there is CC-BY-4.0 for the data files; ``gainmap_hevc_16x16.heic`` is
  synthetic, "Apache-2.0 OR MIT"), pinned at ``LIBULTRAHDR_COMMIT``.
* Wikimedia Commons: ``HeySong_Sarsaparilla_and_noodles_at_886_restaurant_1.jpg`` (CC BY-SA 4.0, a Pixel 9 photo) and
  ``View_from_Napolen_Bridge_-_UHDR.jpg`` (CC BY 4.0, made with libuhdr 1.4.0). Used unchanged as test input only.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import httpx

from src.utils.http_download import USER_AGENT


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

LIBAVIF_COMMIT: Final = '117993187dd24c6ba9cc59c95d1a0467ca0611ae'
LIBULTRAHDR_COMMIT: Final = 'c6fd15cdb2d05d3aaed84b817e4c4a274a4ce600'
_AVIF: Final = (
    f'https://raw.githubusercontent.com/AOMediaCodec/libavif/{LIBAVIF_COMMIT}/tests/data/'
)
_UHDR: Final = (
    f'https://raw.githubusercontent.com/google/libultrahdr/{LIBULTRAHDR_COMMIT}/tests/data/'
)
_COMMONS: Final = 'https://upload.wikimedia.org/wikipedia/commons/'
LICENCE_AVIF: Final = 'BSD-2-Clause (same as libavif)'
LICENCE_UHDR_DATA: Final = 'CC-BY-4.0'
LICENCE_UHDR_HEIC: Final = 'Apache-2.0 OR MIT (synthetic)'
HDR_KINDS: Final = ('gain_map', 'pq', 'hlg')
SDR_KIND: Final = 'none'
FETCH_TIMEOUT_SECONDS: Final = 120.0
MAX_REDIRECTS: Final = 5
FETCH_TRIES: Final = 6
BUSY_STATUSES: Final = (429, 503)
BACKOFF_FIRST_SECONDS: Final = 5.0
BACKOFF_MAX_SECONDS: Final = 120.0


class SampleError(RuntimeError):
    """A sample is missing, or its bytes are not the ones the kit pins."""


@dataclass(frozen=True)
class Sample:
    name: str
    url: str
    sha256: str
    licence: str
    expected: str  # the hdr_kind the reader must serve
    why: str  # the signal that decides it, in words

    @property
    def is_hdr(self) -> bool:
        return self.expected in HDR_KINDS


def _s(name: str, base: str, sha256: str, licence: str, expected: str, why: str) -> Sample:
    return Sample(name, base + name, sha256, licence, expected, why)


SAMPLES: Final[tuple[Sample, ...]] = (
    _s('HeySong_Sarsaparilla_and_noodles_at_886_restaurant_1.jpg',
       _COMMONS + 'd/db/', '7488c2623336395aba631feeb1fc59a7d3f3fc7b3bc116556f6805e7fff78a9b',
       'CC BY-SA 4.0', 'gain_map', 'Ultra HDR v1: hdrgm:Version in the primary'),
    _s('View_from_Napolen_Bridge_-_UHDR.jpg',
       _COMMONS + '8/88/', 'ab764b8f9f35da0d958b4f1e276b69e04e3cfadf99fc8df60c27c92bc88be238',
       'CC BY 4.0', 'gain_map', 'ISO 21496-1 only: the APP2 URN, no hdrgm tag'),
    _s('seine_sdr_gainmap_srgb.jpg', _AVIF,
       '1aaf0a1afa91a485c13e4ad696a3da1fe1ddd2675417e3812a23a9d13f765262',
       LICENCE_AVIF, 'gain_map', 'Adobe gain map JPEG: hdrgm:Version'),
    _s('paris_exif_xmp_gainmap_littleendian.jpg', _AVIF,
       'cea42a04bb4a6a264ee6a972e4c5dad3f0e7eff4f110445af2f46d918fd57923',
       LICENCE_AVIF, 'gain_map', 'Adobe gain map JPEG: hdrgm:Version, Container items'),
    _s('apple_gainmap_v1.jpg', _AVIF,
       '2e4310a0dd37a98678e057e25d936bbc4f936bb6fe17380c0ce99e58ecaa603b',
       LICENCE_AVIF, 'gain_map', 'Apple JPEG gain map: the second image under -ee3'),
    _s('apple_gainmap_v2.jpg', _AVIF,
       '492a94bd0636bcf15b3f560c68142a7783936c1597e78b0d0461d8be7fddc078',
       LICENCE_AVIF, 'gain_map', 'Apple JPEG gain map: the second image under -ee3'),
    _s('apple_gainmap_v3.jpg', _AVIF,
       '071203c2a0ba754852e480a1cb70a1d45ea7476a25a79fc38e4433ea1aabb871',
       LICENCE_AVIF, 'gain_map', 'Apple JPEG gain map, with hdrgm:Version in the second image'),
    _s('seine_sdr_gainmap_srgb.avif', _AVIF,
       'e0ebdb2f1f44c7d901e6b5f817eb2520eace344624cab0d57aaa929d05d6d971',
       LICENCE_AVIF, 'gain_map', 'ISO 21496-1 in AVIF: the tmap brand'),
    _s('seine_hdr_gainmap_srgb.avif', _AVIF,
       '9bf9c6a7606951de07e4079cd63c2cfe379d95139cd99ab9142d8a6ee22d28c7',
       LICENCE_AVIF, 'gain_map', 'tmap brand and a PQ base: the gain map comes first'),
    _s('gainmap_hevc_16x16.heic', _UHDR,
       '6dd810ee6d118d3ce876936d9b265338b94d44cde187bce2ba384ce93edb1b8e',
       LICENCE_UHDR_HEIC, 'gain_map', 'ISO 21496-1 in HEIF: the tmap brand'),
    _s('colors_hdr_rec2020.avif', _AVIF,
       '9980e58ddf718a923f1738c34aad1c72f8e5795ec07e68f1a5f9bd216ca19740',
       LICENCE_AVIF, 'gain_map', 'PQ base and an Adobe gain map item: the gain map comes first'),
    _s('seine_hdr_srgb.avif', _AVIF,
       'b4f440392ad8cdfd398aea0c8817c93d98cfd8cde381bbe430aceae0207e93c8',
       LICENCE_AVIF, 'gain_map', 'PQ base and an Adobe gain map item: the gain map comes first'),
    _s('seine_hdr_rec2020.avif', _AVIF,
       'fd002bd4d51152b1cac533046ebfbc710aca7aaa519c0e7dc59d668aa12313ac',
       LICENCE_AVIF, 'pq', 'TransferCharacteristics 16 (PQ), no gain map'),
    _s('colors_wcg_hdr_rec2020.avif', _AVIF,
       '848d4e3ad357e73c9d7183146ab65ef2e5e4e482183d3617fcb7e31804a54110',
       LICENCE_AVIF, 'pq', 'TransferCharacteristics 16 (PQ), no gain map'),
    # SDR controls: none of the signals above.
    _s('paris_exif_xmp_icc.jpg', _AVIF,
       'a827613b7d2b44b62547a83452d5399f2f42d96b88738032a5fde933cf31263c',
       LICENCE_AVIF, SDR_KIND, 'SDR control with an ICC profile'),
    _s('jpeg_image.jpg', _UHDR,
       'a016a38bbd6480fff19273e25a69ed5382b596e9b402336bbbbca0b12cd8dd05',
       LICENCE_UHDR_DATA, SDR_KIND, 'SDR control'),
    _s('minnie-320x240-yuv.jpg', _UHDR,
       '20a9823397e4ee7dbb9a3e3482f99d9c295e8837b765bd23ddc2eb9e7cb9ec07',
       LICENCE_UHDR_DATA, SDR_KIND, 'SDR control'),
)  # fmt: skip
HDR_COUNT: Final = sum(1 for s in SAMPLES if s.is_hdr)
CONTROL_COUNT: Final = len(SAMPLES) - HDR_COUNT


def expected_kinds() -> dict[str, str]:
    """File name to the ``hdr_kind`` it must read as."""
    return {s.name: s.expected for s in SAMPLES}


def sha256_of_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_bytes(sample: Sample, data: bytes) -> None:
    """Raise :class:`SampleError` unless ``data`` is the pinned file."""
    got = sha256_of_bytes(data)
    if got != sample.sha256:
        raise SampleError(f'{sample.name}: sha256 {got} is not the pinned {sample.sha256}')


def verify_folder(folder: Path, samples: Sequence[Sample] = SAMPLES) -> list[str]:
    """Names of the samples that are missing from ``folder`` or whose bytes are not the pinned ones."""
    bad: list[str] = []
    for s in samples:
        path = folder / s.name
        if not path.is_file() or sha256_of_bytes(path.read_bytes()) != s.sha256:
            bad.append(s.name)
    return bad


def _wait_s(answer: httpx.Response, attempt: int) -> float:
    """The wait a 429 or 503 asks for (``Retry-After`` in seconds), else a doubling step; always bounded."""
    asked = answer.headers.get('retry-after', '')
    step = float(asked) if asked.isdigit() else BACKOFF_FIRST_SECONDS * 2**attempt
    return min(step, BACKOFF_MAX_SECONDS)


def download(url: str, sleep: Callable[[float], None] = time.sleep) -> bytes:
    """One public file over HTTPS (bounded; a failed status raises). A redirect is followed by hand, at most
    ``MAX_REDIRECTS`` of them (the client itself follows none: ``Response.next_request``,
    https://www.python-httpx.org/api/#response). A 429 or 503 waits what ``Retry-After`` says (else a doubling
    step) and asks again, at most ``FETCH_TRIES`` times; the bytes are checked against the pinned hash by the caller."""
    with httpx.Client(
        headers={'User-Agent': USER_AGENT}, timeout=FETCH_TIMEOUT_SECONDS, follow_redirects=False
    ) as client:
        request = client.build_request('GET', url)
        redirects = busy = 0
        while redirects <= MAX_REDIRECTS:
            answer = client.send(request)
            if answer.status_code in BUSY_STATUSES and busy < FETCH_TRIES - 1:
                sleep(_wait_s(answer, busy))
                busy += 1
                continue
            if answer.next_request is None:
                answer.raise_for_status()
                return answer.content
            request = answer.next_request
            redirects += 1
    raise SampleError(f'{url} redirected more than {MAX_REDIRECTS} times')


def fetch_samples(
    folder: Path,
    samples: Sequence[Sample] = SAMPLES,
    get: Callable[[str], bytes] = download,
) -> list[str]:
    """Download every sample not already in ``folder`` with the right bytes; returns the names fetched.

    The bytes are checked before they are written, so a wrong download leaves no file. ``folder`` is a work folder of
    the kit (it is made); the files are never part of the repository.
    """
    folder.mkdir(parents=True, exist_ok=True)
    fetched: list[str] = []
    for s in samples:
        path = folder / s.name
        if path.is_file() and sha256_of_bytes(path.read_bytes()) == s.sha256:
            continue
        data = get(s.url)
        check_bytes(s, data)
        path.write_bytes(data)
        fetched.append(s.name)
    return fetched


def require_verified(folder: Path, samples: Sequence[Sample] = SAMPLES) -> None:
    """The row's own gate: every sample is present with its pinned bytes, or the run stops naming the files."""
    bad = verify_folder(folder, samples)
    if bad:
        raise SampleError(
            f'{len(bad)} sample(s) missing or changed in {folder}: {", ".join(bad)}; '
            'run --prepare hdr to fetch them'
        )
