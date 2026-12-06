"""Stub data for the Phones page and the connect page, on the routes of `contracts/ts/libraryWire.ts`
(`src/schemas/curation/phone.py`): the phones with their served state words, forgetting one, the
connect payload, the device connect and the pairing the signed-in computer approves (`data.pairing` is
what the pairing read answers; a test moves it from `open` to `waiting` as a phone would). Bodies are built from the models' examples through
`fixtures.wire.library_model`; `serve_phones(stub)` returns the `PhonesData` a test reads."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.wire import library_model as model
from stub_data import serve_library


REDIRECT = (
    'io.github.davidamacey.cropwright://connect?code=Xk3v9QzR7mA2pL5tYwB8nC4dFhJ6sUeG&state=k3j9x'
)
CONNECT = {
    'server_url': 'https://photos.example.org',
    'library': 'holiday',
    'local_ca': None,
    'pin': None,
}
PIN = 'BwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwc='
LOCAL_CA = {
    'ca_url': 'https://192.0.2.20:5185/trust/ca.pem',
    'title': 'Remove the certificate warning on the phone (optional)',
    'intro': 'Scanning the connect code is all the app needs.',
    'ios_steps': ['Open the certificate link in Safari.', 'Tap Allow to download the profile.'],
    'android_steps': ['Download the certificate from the link.'],
}
STATE_WORDS = {
    'backed_up': 'Backed up',
    'waiting': 'Waiting',
    'failing': 'Failing',
    'not_seen': 'Not seen for 9 days',
}


def make_phone(n: int, state: str = 'backed_up', **over: Any) -> dict[str, Any]:
    return model(
        'PhoneDevice',
        device_id=f'dev-{n}',
        name=f'Phone {n}',
        state=state,
        state_label=STATE_WORDS[state],
        **over,
    )


PAIRING_CODE = 'Xk3v9QzR7mA2pL5tYwB8nC4dFhJ6sUeG'
PAIRING_ID = '0d9f3c2e-8f4a-4b7e-9a1c-2f6e5d4c3b2a'
# The dialog calls a code expired at `expires_at`, so a stubbed pairing stays valid for the test run.
PAIRING_EXPIRES = '2099-12-06T15:05:00Z'


@dataclass
class PhonesData:
    devices: list[dict[str, Any]]
    writes: list[tuple[str, Any]] = field(default_factory=list)
    pairing: dict[str, Any] = field(default_factory=dict)


def serve_phones(
    stub: Any,
    devices: list[dict[str, Any]] | None = None,
    connect_answer: dict[str, Any] | None = None,
) -> PhonesData:
    serve_library(stub, total=240, n_months=6)
    data = PhonesData(
        devices
        if devices is not None
        else [
            make_phone(1),
            make_phone(2, 'waiting', waiting=40),
            make_phone(3, 'failing', failed=3, last_error='The photo was too large'),
            make_phone(4, 'not_seen'),
        ]
    )
    stub.on(
        'GET',
        r'/library/phone/devices(\?|$)',
        lambda _r, _m: model('PhoneDevices', devices=list(data.devices), total=len(data.devices)),
    )

    def forget(_request: Any, match: Any) -> Any:
        device_id = match.group(1)
        gone = next(d for d in data.devices if d['device_id'] == device_id)
        data.devices = [d for d in data.devices if d is not gone]
        data.writes.append(('forget', device_id))
        return gone

    stub.on('DELETE', r'/library/phone/devices/([^/?]+)$', forget)
    stub.on('GET', r'/library/phone/connect$', model('PhoneConnect', **(connect_answer or CONNECT)))

    def connect(request: Any, _match: Any) -> Any:
        data.writes.append(('connect', request.post_data_json))
        return model('DeviceConnectAnswer', redirect=REDIRECT)

    stub.on('POST', r'/account/devices/connect$', connect)
    _serve_pairing(stub, data)
    return data


def _serve_pairing(stub: Any, data: PhonesData) -> None:
    data.pairing = model(
        'PhonePairing',
        state='open',
        device_name=None,
        platform=None,
        expires_at=PAIRING_EXPIRES,
        poll_after_s=1,
    )

    def start(request: Any, _match: Any) -> Any:
        data.writes.append(('pairing_start', request.post_data_json))
        return model(
            'PhonePairingStarted',
            state='open',
            device_name=None,
            platform=None,
            poll_after_s=1,
            expires_at=PAIRING_EXPIRES,
            code=PAIRING_CODE,
        )

    def verdict(_request: Any, match: Any) -> Any:
        data.writes.append((match.group(1), PAIRING_ID))
        state = 'approved' if match.group(1) == 'approve' else 'denied'
        data.pairing = {**data.pairing, 'state': state}
        return data.pairing

    stub.on('POST', r'/account/devices/pairings$', start)
    stub.on('GET', rf'/account/devices/pairings/{PAIRING_ID}$', lambda _r, _m: data.pairing)
    stub.on('POST', rf'/account/devices/pairings/{PAIRING_ID}/(approve|deny)$', verdict)
