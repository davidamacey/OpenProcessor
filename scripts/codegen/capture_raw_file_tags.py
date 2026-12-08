"""Tag sets read by ExifTool 12.76 (``-j -G1 -n``, the capture tags only) from public camera files of
raw.pixls.us (https://raw.pixls.us/, CC0), for ``capture_cases.py``.

Each one is the shape of a file whose capture the library showed wrongly or not at all in the
chapter 4 gate (a RAW with a JPEG inside, a JPEG with a RAW name, a camera that never set its clock,
a position the camera flags void or fills with zeros). The values are the files' own; serial numbers
and free texts are left out.
"""

from __future__ import annotations

from typing import Any, Final


RAW_FILE_TAGS: Final[dict[str, dict[str, Any]]] = {
    # CR3: the Exif values sit in the file's CMT boxes, ExifTool prints them under ExifIFD and
    # IFD0; QuickTime:CreateDate carries a zone of its own
    'canon_eos_r8_cr3': {
        'ExifIFD:DateTimeOriginal': '2023:05:20 15:48:57',
        'ExifIFD:OffsetTimeOriginal': '-04:00',
        'ExifIFD:SubSecTimeOriginal': 34,
        'ExifIFD:CreateDate': '2023:05:20 15:48:57',
        'ExifIFD:OffsetTimeDigitized': '-04:00',
        'ExifIFD:SubSecTimeDigitized': 34,
        'IFD0:Make': 'Canon',
        'IFD0:Model': 'Canon EOS R8',
        'ExifIFD:LensModel': 'EF24-105mm f/4L IS II USM',
        'ExifIFD:FocalLength': 42,
        'IFD0:Orientation': 1,
        'QuickTime:CreateDate': '2023:05:20 15:48:57-04:00',
    },
    'canon_eos_r5m2_cr3': {
        'ExifIFD:DateTimeOriginal': '2024:08:20 12:15:58',
        'ExifIFD:OffsetTimeOriginal': '+02:00',
        'ExifIFD:SubSecTimeOriginal': 48,
        'ExifIFD:CreateDate': '2024:08:20 12:15:58',
        'ExifIFD:OffsetTimeDigitized': '+02:00',
        'ExifIFD:SubSecTimeDigitized': 48,
        'IFD0:Make': 'Canon',
        'IFD0:Model': 'Canon EOS R5m2',
        'ExifIFD:LensModel': 'RF135mm F1.8 L IS USM',
        'ExifIFD:FocalLength': 135,
        'IFD0:Orientation': 1,
        'QuickTime:CreateDate': '2024:08:20 06:15:58-04:00',
    },
    # A phone's .dng and a Raspberry Pi .raw that are JPEGs by content
    'samsung_jpeg_named_dng': {
        'ExifIFD:DateTimeOriginal': '2020:04:02 18:19:31',
        'IFD0:Make': 'samsung',
        'IFD0:Model': 'SM-G973U',
        'ExifIFD:FocalLength': 4.3,
        'IFD0:Orientation': 1,
        'Composite:GPSLatitude': 37.3016666666667,
        'Composite:GPSLongitude': -78.3952777777778,
    },
    'raspberrypi_jpeg_named_raw': {
        'ExifIFD:DateTimeOriginal': '2020:11:20 21:00:39',
        'ExifIFD:CreateDate': '2020:11:20 21:00:39',
        'IFD0:Make': 'RaspberryPi',
        'IFD0:Model': 'RP_imx477',
    },
    # A real position with the status flag void: the product reads no location
    'hasselblad_void_fix_dng': {
        'ExifIFD:DateTimeOriginal': '2022:01:30 18:03:09',
        'ExifIFD:CreateDate': '2022:01:30 18:03:09',
        'IFD0:Make': 'Hasselblad',
        'IFD0:Model': 'L2D-20c',
        'ExifIFD:FocalLength': 12.29,
        'ExifIFD:FocalLengthIn35mmFormat': 24,
        'IFD0:Orientation': 1,
        'GPS:GPSStatus': 'V',
        'GPS:GPSMapDatum': 'WGS-84',
        'Composite:GPSLatitude': -33.79967075,
        'Composite:GPSLongitude': 151.296630333333,
        'Composite:GPSAltitude': 77.781,
    },
    # A date whose month and day have one digit: not the Exif form, so no time
    'yuneec_unpadded_date_dng': {
        'ExifIFD:DateTimeOriginal': '2017:5:16 16:44:18',
        'ExifIFD:CreateDate': '2017:5:16 16:44:18',
        'IFD0:Make': 'Yuneec',
        'IFD0:Model': 'CGO3P',
        'IFD0:Orientation': 1,
        'Composite:GPSLatitude': 47.4620754999722,
        'Composite:GPSLongitude': 8.77092919997222,
        'Composite:GPSAltitude': 137,
    },
    # A clock that was never set
    'olympus_unset_clock_orf': {
        'ExifIFD:DateTimeOriginal': '0000:00:00 00:00:00',
        'ExifIFD:CreateDate': '0000:00:00 00:00:00',
        'IFD0:Make': 'OLYMPUS IMAGING CORP.',
        'IFD0:Model': 'E-PM2',
        'ExifIFD:LensModel': 'LEICA DG SUMMILUX 25/F1.4 ',
        'ExifIFD:FocalLength': 25,
        'IFD0:Orientation': 1,
    },
    # A latitude and a longitude of 17056881.85 degrees, void, with a zero GPS clock
    'panasonic_huge_latitude_rw2': {
        'ExifIFD:DateTimeOriginal': '2017:02:20 11:30:20',
        'ExifIFD:CreateDate': '2017:02:20 11:30:20',
        'IFD0:Make': 'Panasonic',
        'IFD0:Model': 'DMC-TZ61',
        'ExifIFD:FocalLength': 19,
        'ExifIFD:FocalLengthIn35mmFormat': 124,
        'IFD0:Orientation': 1,
        'GPS:GPSDateStamp': '0000:00:00',
        'GPS:GPSTimeStamp': '00:00:00',
        'GPS:GPSStatus': 'V',
        'GPS:GPSMapDatum': 'WGS-84   ',
        'Composite:GPSLatitude': 17056881.853375,
        'Composite:GPSLongitude': 17056881.853375,
        'Composite:GPSDateTime': '0000:00:00 00:00:00Z',
    },
    # Exactly 0,0 with an altitude of 0: no location
    'dji_zero_fix_dng': {
        'ExifIFD:DateTimeOriginal': '2017:02:02 16:39:10',
        'ExifIFD:CreateDate': '2017:02:02 16:39:10',
        'IFD0:Make': 'DJI',
        'IFD0:Model': 'FC220',
        'ExifIFD:FocalLength': 4.7,
        'ExifIFD:FocalLengthIn35mmFormat': 26,
        'IFD0:Orientation': 1,
        'Composite:GPSLatitude': 0,
        'Composite:GPSLongitude': 0,
        'Composite:GPSAltitude': 0,
    },
    # A TIFF with camera make and model but no ExifIFD time (its date is in IFD0)
    'sinar_tiff_sti': {
        'IFD0:Make': 'Sinar AG',
        'IFD0:Model': 'Sinarback eVolution 75, Sinar p3 / f3',
        'IFD0:Orientation': 1,
    },
    'ricoh_dng': {
        'ExifIFD:DateTimeOriginal': '2018:05:15 13:28:24',
        'ExifIFD:CreateDate': '2018:05:15 13:28:24',
        'IFD0:Make': 'RICOH',
        'IFD0:Model': 'RICOH GX200',
        'ExifIFD:FocalLength': 5.1,
        'IFD0:Orientation': 1,
    },
}
