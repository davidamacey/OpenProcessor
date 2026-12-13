"""The served words of the phone app's server side: the sentence of every refusal, the words of a
phone's state and, from chapter 17, the words of a photo's HDR kind and of a phone's hints (UX rule 3.9: the app and the web page show these, they decide none).

Pure words, no logic beyond picking one. Each refusal code is also a member of ``ErrorCode``
(``src/schemas/curation/config_common.py``); ``quota_exceeded`` is the code chapter 13 gives the quota,
reused here, not a second one. The lanes of the feed, the devices and the uploads append sentences of
their own below and serve them as written.
"""

from __future__ import annotations

from typing import Final, Literal

from src.domain import phone_processing


HdrKind = Literal['none', 'gain_map', 'pq', 'hlg']
HintKind = Literal['text', 'labels', 'quality', 'aesthetics']
PassState = Literal['idle', 'running', 'deferred']
PASS_STATES: Final[tuple[PassState, ...]] = ('idle', 'running', 'deferred')
"""Where the phone's backup pass is: ``running`` (uploading now), ``deferred`` (waiting for the system to let it run:
power, network, or the app in the background) or ``idle``."""
DeviceState = Literal['backed_up', 'processing', 'waiting', 'failing', 'not_seen']
DEVICE_STATES: Final[tuple[DeviceState, ...]] = (
    'backed_up',
    'processing',
    'waiting',
    'failing',
    'not_seen',
)

DEVICE_STATE_WORDS: Final[dict[DeviceState, str]] = {
    'backed_up': 'Backed up',
    'processing': 'Processing on the server',
    'waiting': 'Waiting',
    'failing': 'Failing',
    'not_seen': 'Not seen',
}
NOT_SEEN_DAYS: Final = 'Not seen for {days} days'
NOT_SEEN_ONE_DAY: Final = 'Not seen for 1 day'

REFUSAL_WORDS: Final[dict[str, str]] = {
    'device_not_found': (
        'This phone is not registered with this library. Connect it again from the app.'
    ),
    'sync_type_unknown': (
        'The app asked for a kind of change this server does not send. '
        'Update the app or the server so they match.'
    ),
    'photo_withheld': 'This photo is not available to phones.',
    'digest_mismatch': (
        'The file that arrived is not the file the phone sent, so it was not kept. '
        'The phone will send it again.'
    ),
    'upload_too_large': 'This file is larger than this server accepts from a phone.',
    'photo_too_large': 'This photo is too large for this server to read, so it was not kept.',
    'upload_role_invalid': 'The phone named a part of a photo that this server does not know.',
    'upload_original_unknown': 'This part names an original that this server does not know.',
    'library_not_writable': (
        'This library cannot take photos from this phone. Only its owner can back up into it.'
    ),
    'credential_refused': ('The server did not accept this phone. Connect the phone again.'),
    'device_code_invalid': (
        'That sign-in code is not valid or has run out. Start again from the phone.'
    ),
    # RFC 8628 section 3.5: the answers of the pairing's token route while the phone waits
    'authorization_pending': 'Waiting for the computer to approve this phone.',
    'slow_down': 'The phone asked too often. It waits a little longer before it asks again.',
    'access_denied': 'The computer turned this phone away. Scan the code again to try once more.',
    'expired_token': (  # nosec B105 - the RFC 8628 error code and its sentence, not a secret
        'The code ran out before the phone was approved. Show a new code and scan it.'
    ),
    'pairing_not_found': 'This phone request is not one of yours, or it has gone.',
    'pairing_not_waiting': (
        'This phone request is not waiting for you: it was answered, it ran out, or no phone has scanned it yet.'
    ),
    'quota_exceeded': 'There is not enough space left in your allowance for this file.',
    'processing_backlog': (
        'The server is still processing earlier photos. The phone will send this one shortly.'
    ),
    'upload_original_not_stored': phone_processing.ORIGINAL_NOT_STORED_WORDS,
    'processing_failed': phone_processing.PROCESSING_FAILED_WORDS,
}
REFUSAL_CODES: Final[tuple[str, ...]] = tuple(REFUSAL_WORDS)
UPLOAD_RESULTS: Final = ('accepted', 'duplicate', 'member')
"""The values of the ``OP-Result`` header that ends an upload: the original was kept and its processing is queued (its
photo is not in the library yet), the library already holds those bytes, or a part of a photo was kept (the part is recorded
on its original, now or when that original is stored)."""
FORGET_BODY: Final = (
    'This library stops backing up this phone and its key is ended. The photos already backed up '
    'stay in the library. To back up again, connect the phone again.'
)
CONNECT_HELP: Final = 'Open the Cropwright app on your iPhone and scan this code'
CONNECT_COPY_HELP: Final = 'Or type the address and library in the app'
LOCAL_CA_TITLE: Final = 'Remove the certificate warning on the phone (optional)'
LOCAL_CA_INTRO: Final = (
    'Scanning the connect code is all the app needs. The phone browser that opens for sign-in does not '
    "know this server's certificate and warns once: choose to continue to the page. To stop the "
    'warning, trust the certificate on the phone: scan this code with the phone camera or open the link.'
)
# iPhone: the profile download and the separate full-trust switch of Apple's "Trust manually installed
# certificate profiles" (https://support.apple.com/en-us/102390).
LOCAL_CA_IOS_STEPS: Final[tuple[str, ...]] = (
    (
        'Open the certificate link in Safari. Safari warns about the connection because the certificate '
        'is not trusted yet: tap Show Details, then visit this website.'
    ),
    'Tap Allow to download the profile, then tap Close.',
    'Open Settings, tap Profile Downloaded, then tap Install and enter the passcode.',
    (
        'Open Settings > General > About > Certificate Trust Settings and turn on Enable full trust for '
        'this certificate.'
    ),
    'Open the Cropwright app and scan the connect code.',
)
LOCAL_CA_ANDROID_STEPS: Final[tuple[str, ...]] = (
    'Download the certificate from the link.',
    (
        'Open Settings > Security > Encryption and credentials > Install a certificate > CA certificate '
        '(the menu names differ by maker) and choose the file.'
    ),
    'Use the debug build of the app: a release build trusts only public authorities.',
)
FEED_HELD: Final = (
    'New changes are reaching phones late: the server has had a transaction open for {seconds} seconds. '
    'It clears when that transaction ends.'
)


def feed_held_words(seconds: int) -> str:
    """The sentence of the Phones list while the feed is held back for ``seconds``."""
    return FEED_HELD.format(seconds=seconds)


def not_seen_words(days: int) -> str:
    """The words of a phone that has not reported for ``days`` whole days."""
    return NOT_SEEN_ONE_DAY if days == 1 else NOT_SEEN_DAYS.format(days=days)


UPLOAD_REQUEST_WORDS: Final = (
    'The phone did not describe this file in a way the server understands ({what}). '
    'Update the app or the server so they match.'
)
UPLOAD_UNREADABLE_WORDS: Final = 'This file could not be read as a photo, so it was not kept.'
UPLOAD_UNREADABLE_VIDEO_WORDS: Final = 'This file could not be read as a video, so it was not kept.'
PHOTO_TOO_LARGE_WORDS: Final = (
    'This photo is too large for this server to read, so it was not kept. The server reads photo '
    'files up to {cap_mib} MiB, and only pictures it has the memory to decode. Make the photo '
    'smaller, or ask the person who runs the server to raise the limit.'
)
UPLOAD_BUSY_WORDS: Final = 'The server cannot take this file just now. The phone will try again.'


def photo_too_large_words(cap_mib: int) -> str:
    """The sentence for a photo the engine will not read for its size; ``cap_mib`` is the file limit."""
    return PHOTO_TOO_LARGE_WORDS.format(cap_mib=cap_mib)


def upload_request_words(what: str) -> str:
    """The sentence for an upload whose description is missing or malformed; ``what`` names the part."""
    return UPLOAD_REQUEST_WORDS.format(what=what)


HDR_KIND_WORDS: Final[dict[HdrKind, str]] = {
    'none': 'Standard range',
    'gain_map': 'HDR (gain map)',
    'pq': 'HDR (PQ)',
    'hlg': 'HDR (HLG)',
}
HINT_KIND_WORDS: Final[dict[HintKind, str]] = {
    'text': 'Text read on the phone',
    'labels': 'Labels from the phone',
    'quality': 'Capture quality from the phone',
    'aesthetics': 'Aesthetics score from the phone',
}
# Title drafts: each code is also a member of ``ErrorCode`` once the route that refuses with it is built.
FEATURE_REFUSAL_WORDS: Final[dict[str, str]] = {
    'hints_off': 'This server does not keep what phones read in photos.',
    'title_drafts_off': 'This server does not take title drafts from phones.',
    'title_facts_changed': (
        'This memory changed after the phone read it, so the draft was not kept. '
        'The phone will draft it again.'
    ),
}
HINT_WORDS: Final[dict[str, str]] = {
    'hint_kind_not_kept': (
        'Some readings are of a kind this library does not keep while its faces setting is off, '
        'so they were not kept.'
    ),
    'hint_photo_not_in_view': (
        'Some photos are not ones this phone may send readings for, so their readings were not kept.'
    ),
}
