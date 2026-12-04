"""The format samples and the motion-photo set of chapter 9 (lane EK9).

Documentation read: Pillow's writers (https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html:
AVIF, MPO with ``save_all``, JPEG 2000, TIFF, WebP, GIF, BMP, PNG); the Android Motion Photo format 1.0
(https://developer.android.com/media/platform/motion-photo-format: the primary image's XMP holds
``Camera:MotionPhoto`` and a ``Container:Directory`` of ``Container:Item`` with ``Item:Mime``, ``Item:Semantic``,
``Item:Length`` and ``Item:Padding``; the video is the last item and its start is the file size minus its
``Item:Length``); ExifTool's ``-xmp<=`` copies a whole XMP packet into a file (https://exiftool.org/exiftool_pod.html).
"""

from __future__ import annotations

import hashlib
import subprocess
from typing import TYPE_CHECKING, Any

from scripts.bench._eval_sets_ch9 import DEFAULT_SEED, Source, finish


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from scripts.bench._eval_sets_ch9 import Exif, WorkTree

SAMPLE_EDGE = 640
PILLOW_FORMATS = {
    'jpg': 'JPEG', 'jpeg': 'JPEG', 'png': 'PNG', 'gif': 'GIF', 'bmp': 'BMP', 'webp': 'WEBP',
    'tif': 'TIFF', 'tiff': 'TIFF', 'avif': 'AVIF', 'jp2': 'JPEG2000', 'j2k': 'JPEG2000',
}  # fmt: skip
INSP_TRAILER = (
    b'\x00INSV-kit-trailer\x00' * 8
)  # a JPEG with data after its end, as the 360 camera format has
CONVERT_TIMEOUT_SECONDS = 60
MOTION_GOOD = 8
MOTION_PRIMARY = 'image/jpeg'
MOTION_NS = (
    'xmlns:Camera="http://ns.google.com/photos/1.0/camera/" '
    'xmlns:Container="http://ns.google.com/photos/1.0/container/" '
    'xmlns:Item="http://ns.google.com/photos/1.0/container/item/"'
)
# the claim of a crafted file: a fixed text, or an offset from the file size or from the clip size
CRAFTED_TEXT = {
    'length_minus_one': '-1',
    'length_minus_one_thousand': '-1000',
    'length_int64_max': '9223372036854775807',
    'length_wraps_32_bits': '4294967297',
    'length_zero': '0',
    'length_not_a_number': 'abc',
}
CRAFTED_FROM_FILE = {
    'length_past_the_file': 100_000,
    'length_is_the_file_size': 0,
    'length_is_the_file_size_plus_one': 1,
}
# a video start of (file size - clip - 50000) is inside the JPEG data; (... + 10) is 10 bytes before its end
CRAFTED_FROM_CLIP = {
    'start_inside_the_jpeg_data': 50_000,
    'start_ten_bytes_before_the_jpeg_end': 10,
}
CRAFTED = (*CRAFTED_FROM_FILE, *CRAFTED_FROM_CLIP, *CRAFTED_TEXT)
PADDING_PAST_END = 10**9
GPANO_TAG = 'XMP-GPano:ProjectionType'


def motion_packet(length: str, padding: str = '0') -> str:
    """The XMP packet of a motion photo whose video item claims ``length`` bytes and the primary ``padding``."""
    item = '<rdf:li rdf:parseType="Resource"><Container:Item {a}/></rdf:li>'
    primary = f'Item:Mime="{MOTION_PRIMARY}" Item:Semantic="Primary" Item:Length="0" Item:Padding="{padding}"'
    video = (
        f'Item:Mime="video/mp4" Item:Semantic="MotionPhoto" Item:Length="{length}" Item:Padding="0"'
    )
    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description rdf:about="" {MOTION_NS} Camera:MotionPhoto="1" Camera:MotionPhotoVersion="1" '
        'Camera:MotionPhotoPresentationTimestampUs="0"><Container:Directory><rdf:Seq>'
        f'{item.format(a=primary)}{item.format(a=video)}'
        '</rdf:Seq></Container:Directory></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    )


def claim_text(case: str, file_size: int, clip_size: int) -> str:
    """The ``Item:Length`` text a crafted file claims."""
    if case in CRAFTED_TEXT:
        return CRAFTED_TEXT[case]
    if case in CRAFTED_FROM_FILE:
        return str(file_size + CRAFTED_FROM_FILE[case])
    return str(clip_size + CRAFTED_FROM_CLIP[case])


def _end_at_image_end(path: Path) -> None:
    """Cut anything after the JPEG's last end-of-image marker: a Commons still can end ``FF D9 0A``, and the
    motion photo format counts a byte between the image and the video as primary ``Padding``, which these files
    declare as 0 (so a reader that checks the image end refuses the file, rightly)."""
    data = path.read_bytes()
    end = data.rfind(b'\xff\xd9')
    if end != -1 and end + 2 < len(data):
        path.write_bytes(data[: end + 2])


def write_motion_photo(
    tree: WorkTree,
    exif: Exif,
    jpeg: Path,
    clip: bytes,
    dest: str,
    length: str | None,
    padding: str = '0',
) -> Path:
    """``jpeg`` with the packet in its XMP and ``clip`` appended last. ``length`` is the claim (the clip's size when None)."""
    out = tree.copy(jpeg, 'motion', 'photos', dest)
    claim = length if length is not None else str(len(clip))
    exif.write_xmp(out, motion_packet(claim, padding).encode())
    _end_at_image_end(out)
    with out.open('ab') as handle:
        handle.write(clip)
    return out


def make_motion(
    tree: WorkTree,
    jpegs: Sequence[Path],
    clip: Path,
    sources: Sequence[Source],
    exif: Exif,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """``MOTION_GOOD`` motion photos (JPEG plus the public clip appended) and one crafted bad file per ``CRAFTED``
    claim, plus a primary padding that starts the video past the end of the file."""
    need = MOTION_GOOD + len(CRAFTED) + 1
    if len(jpegs) < need:
        raise SystemExit(f'the motion set needs {need} photos, got {len(jpegs)}')
    data = clip.read_bytes()
    truth: dict[str, Any] = {'good': [], 'bad': [], 'clip_sha256': hashlib.sha256(data).hexdigest()}
    pool = iter(sorted(jpegs))
    for i in range(MOTION_GOOD):
        name = f'good{i:02d}MP.jpg'
        write_motion_photo(tree, exif, next(pool), data, name, None)
        truth['good'].append({'file': name, 'video_length': len(data)})
    for case in CRAFTED:
        name = f'bad_{case}MP.jpg'
        jpeg = next(pool)
        size = len(write_motion_photo(tree, exif, jpeg, data, name, '0').read_bytes())
        text = claim_text(case, size, len(data))
        # the claim's digits move the XMP's size, so the claim is settled by repetition
        for _ in range(3):
            size = len(write_motion_photo(tree, exif, jpeg, data, name, text).read_bytes())
            settled = claim_text(case, size, len(data))
            if settled == text:
                break
            text = settled
        truth['bad'].append({'file': name, 'case': case, 'claimed_length': text, 'file_size': size})
    name = 'bad_padding_past_the_endMP.jpg'
    size = len(
        write_motion_photo(
            tree, exif, next(pool), data, name, None, str(PADDING_PAST_END)
        ).read_bytes()
    )
    truth['bad'].append(
        {
            'file': name,
            'case': 'padding_past_the_end',
            'claimed_length': str(len(data)),
            'file_size': size,
        }
    )
    return finish(
        tree, 'motion', seed=seed, sources=sources, origin={'': sources[0].name, 'photos/good': sources[0].name},
        truth=truth,
    )  # fmt: skip


def make_formats(
    tree: WorkTree,
    photos: Mapping[str, Path],
    given: Mapping[str, tuple[Path, Source]],
    source: Source,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """One sample per extension. ``photos`` maps an extension to the COCO photo it is made from (Pillow writes
    its formats, ImageMagick ``convert`` the PSD, a JPEG with a trailer the ``insp``); ``given`` maps an extension
    to a public file kept as it is (jxl, svg, heic) with its own source."""
    from PIL import Image

    made: dict[str, str] = {}
    used = {source.name: source}
    origin: dict[str, str] = {}
    for ext, photo in photos.items():
        dest = tree.under('formats', 'samples', f'sample.{ext}')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(photo) as opened:
            image = opened.convert('RGB')
        image.thumbnail((SAMPLE_EDGE, SAMPLE_EDGE))
        if ext in PILLOW_FORMATS:
            image.save(dest, format=PILLOW_FORMATS[ext])
            made[ext] = f'Pillow {Image.__version__}'
        elif ext == 'mpo':
            image.save(
                dest,
                format='MPO',
                save_all=True,
                append_images=[image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)],
            )
            made[ext] = f'Pillow {Image.__version__} (two frames of one photo)'
        elif ext == 'psd':
            png = tree.under('formats', '_psd_source.png')
            image.save(png)
            subprocess.run(  # nosec B603 B607  fixed argv list, no shell, paths made here
                ['convert', str(png), str(dest)], check=True, timeout=CONVERT_TIMEOUT_SECONDS
            )
            png.unlink()
            made[ext] = 'ImageMagick convert'
        elif ext == 'insp':
            image.save(dest, format='JPEG')
            dest.write_bytes(dest.read_bytes() + INSP_TRAILER)
            made[ext] = f'Pillow {Image.__version__} JPEG with a trailer after its end'
        else:
            raise SystemExit(f'no maker for the format {ext!r}')
        origin[f'samples/sample.{ext}'] = source.name
    for ext, (path, given_source) in given.items():
        tree.copy(path, 'formats', 'samples', f'sample.{ext}')
        used[given_source.name] = given_source
        origin[f'samples/sample.{ext}'] = given_source.name
        made[ext] = 'public file, unchanged'
    return finish(
        tree,
        'formats',
        seed=seed,
        sources=list(used.values()),
        origin=origin,
        truth={'made_by': made},
    )


def make_panoramas(
    tree: WorkTree, rows: Sequence[Mapping[str, Any]], exif: Exif, seed: int = DEFAULT_SEED
) -> dict[str, Any]:
    """Fetched equirectangular photos (``rows``: path, source). A file that lacks the GPano projection gets
    ``ProjectionType=equirectangular`` written and the truth says ``written``; the others stay ``present``."""
    from pathlib import Path

    gpano: dict[str, str] = {}
    used: dict[str, Source] = {}
    origin: dict[str, str] = {}
    for row in rows:
        source = Source(**row['source'])
        path = Path(row['path'])
        dest = tree.copy(path, 'panorama', 'photos', path.name)
        if exif.get_tag(dest, GPANO_TAG) is None:
            exif.set_tags(dest, {GPANO_TAG: 'equirectangular'})
            gpano[path.name] = 'written'
        else:
            gpano[path.name] = 'present'
        used[source.name] = source
        origin[f'photos/{path.name}'] = source.name
    return finish(
        tree,
        'panorama',
        seed=seed,
        sources=list(used.values()),
        origin=origin,
        truth={'gpano': gpano},
    )
