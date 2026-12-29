"""The iPhone gate's own verdicts (phone/e2e/ios_gate.py) with a pretended phone and server: a cut that cut nothing, a
clip of other bytes, a new photo that never arrives and a photo the person did not show the app each fail their step.
What the acts do on a simulator is proved only by the gate's own run on the Mac."""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'phone' / 'e2e'))

import ios_gate
from gate import FIRST


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class PretendServer:
    """What each library stores: image id to (original, clip)."""

    def __init__(self) -> None:
        self.stored: dict[str, dict[str, tuple[bytes, bytes | None]]] = {}
        self.up = True

    def photos(self, slug: str) -> dict[str, Any]:
        return {key: {} for key in self.stored.get(slug, {})}

    def originals(self, slug: str) -> dict[str, str]:
        return {i: digest(files[0]) for i, files in self.stored.get(slug, {}).items()}

    def detail(self, slug: str, image_id: str) -> dict[str, Any]:
        clip = self.stored[slug][image_id][1]
        return {'files': [{'role': 'motion'}] if clip is not None else []}

    def clip_sha256(self, slug: str, image_id: str) -> str:
        return digest(self.stored[slug][image_id][1] or b'')

    def make_library(self, slug: str, name: str) -> None:
        self.stored[slug] = {}

    def devices(self, slug: str) -> list[dict[str, Any]]:
        row = {'device_id': 'one', 'waiting': 0, 'processing': 0, 'failed': 0, 'not_stored': 0}
        return [{**row, 'backed_up': len(self.stored.get(slug, {}))}]

    @staticmethod
    def wait(ready: Any, what: str, *_limits: float, **_pace: float) -> Any:
        for _ in range(2000):
            if answer := ready():
                return answer
            time.sleep(0.001)
        raise TimeoutError(what)


class PretendPhone(ios_gate.IosGate):
    """The gate with the simulator, the encoder and the acts pretended; ``sends`` is what a backup uploads."""

    def __init__(self, tmp: Path) -> None:
        self.server = PretendServer()
        self.seed, self.out, self.udid = tmp / 'seed', tmp / 'out', 'sim'
        self.held: dict[str, str] = {}
        self.on_phone: dict[str, bytes] = {}
        self.waiting_when_gone = 1
        self.sends = lambda files: files
        self.chosen: list[str] = []
        self.library = FIRST

    def simctl(self, *args: str, check: bool = True) -> bytes:
        return b''

    def pair(self, slug: str, products: Any = None) -> str:
        self.library = slug
        return 'phone'

    def reachable(self, wanted: bool) -> None:
        self.server.up = wanted

    def heic(self, photo: Path) -> Path:
        made = self.out / 'heic' / photo.stem / f'{photo.stem}.heic'
        made.parent.mkdir(parents=True, exist_ok=True)
        made.write_bytes(b'heic' + photo.read_bytes())
        return made

    def add(self, folder: Path) -> dict[str, str]:
        files = {f.name: f.read_bytes() for f in Path(folder).rglob('*') if f.is_file()}
        self.on_phone.update(files)
        return {name: digest(data) for name, data in files.items() if not name.endswith('.mov')}

    def back_up(self, files: dict[str, bytes]) -> None:
        stills = {n: d for n, d in files.items() if not n.endswith('.mov')}
        for name, data in self.sends(stills).items():
            clip = files.get(Path(name).stem + '.mov')
            self.server.stored.setdefault(self.library, {})[name] = (data, clip)

    def walk(self, test: str, **facts: Any) -> dict[str, Any]:
        if test == 'testLoseTheServerWhileSending':
            (facts['signals'] / 'sending').touch()
            while not (facts['signals'] / 'gone').exists():
                pass
            assert not self.server.up
            return {'waiting': self.waiting_when_gone, 'sending': 'Backing up 1 of 2'}
        if test == 'testStartWithNoPhotos':
            self.on_phone = {}
        if test == 'testBackUpToTheEnd':
            self.back_up(self.on_phone)
        if test == 'testShowTheAppOnePhotoAndOneVideo':
            self.back_up({name: self.on_phone[name] for name in self.chosen})
        count = len(self.on_phone)
        return {
            'waiting': 0,
            'failed': 0,
            'backed_up': len(self.server.photos(self.library)),
            'files': count,
            'photos': count,
            'frames': 9,
        }


@pytest.fixture
def gate(tmp_path: Path) -> PretendPhone:
    for name, content in {
        'ios_first/IMG_000.jpg': b'photo',
        'ios_first/LIVE_0.jpg': b'still',
        'ios_first/LIVE_0.mov': b'clip',
        'ios_first/CLIP_1.mp4': b'video',
        'upgrade_later/NEW_0.jpg': b'new 0',
        'upgrade_later/NEW_1.jpg': b'new 1',
    }.items():
        file = tmp_path / 'seed' / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)
    phone = PretendPhone(tmp_path)
    phone.held = phone.add(phone.seed / 'ios_first')
    return phone


def test_a_server_lost_while_a_file_waits_is_a_cut(gate: PretendPhone) -> None:
    gate.server.stored[FIRST] = {'IMG_000.jpg': (b'photo', None)}
    cut = gate.lose_the_server_while_sending(FIRST, 3)
    assert (cut['in_library'], cut['waiting_on_the_phone']) == (1, 1)
    assert gate.server.up


@pytest.mark.parametrize(('stored', 'waiting'), [(3, 1), (1, 0)])
def test_a_server_lost_after_every_file_was_through_is_no_cut(
    gate: PretendPhone, stored: int, waiting: int
) -> None:
    gate.server.stored[FIRST] = {str(n): (b'', None) for n in range(stored)}
    gate.waiting_when_gone = waiting
    with pytest.raises(AssertionError, match='no transfer was cut'):
        gate.lose_the_server_while_sending(FIRST, 3)
    assert gate.server.up


def test_an_act_that_fails_before_it_sends_ends_the_step(
    gate: PretendPhone, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(test: str, **facts: Any) -> dict[str, Any]:
        raise AssertionError('Backing up N of M')

    monkeypatch.setattr(gate, 'walk', fails)
    with pytest.raises(AssertionError, match='Backing up N of M'):
        gate.lose_the_server_while_sending(FIRST, 3)


def test_the_clip_of_a_live_photo_is_compared_by_its_bytes(gate: PretendPhone) -> None:
    gate.back_up(gate.on_phone)
    assert gate.step_live_photos() == {'live_photos': 1}
    gate.server.stored[FIRST]['LIVE_0.jpg'] = (b'still', b'another clip')
    with pytest.raises(AssertionError, match=r'SHA-256 of LIVE_0\.mov'):
        gate.step_live_photos()


def test_a_new_photo_has_to_reach_the_library(gate: PretendPhone) -> None:
    gate.on_phone.pop('LIVE_0.mov')
    assert gate.step_a_new_photo_while_paired() == {'photo': 'NEW_0.heic'}
    gate.server.stored.clear()
    gate.sends = lambda files: {n: d for n, d in files.items() if not n.endswith('.heic')}
    with pytest.raises(AssertionError):
        gate.step_a_new_photo_while_paired()


def test_limited_access_backs_up_what_was_shown_and_nothing_else(gate: PretendPhone) -> None:
    gate.chosen = ['NEW_1.heic', 'CLIP_1.mp4']
    assert gate.step_limited_access() == {'frames': 9}
    gate.chosen = ['NEW_0.heic', 'NEW_1.heic', 'CLIP_1.mp4']
    with pytest.raises(AssertionError, match='kinds of the files in the library'):
        gate.step_limited_access()


def test_the_gate_reads_the_digest_of_a_clip_from_the_phones_member_route() -> None:
    asked: list[str] = []

    def call(method: str, path: str, raw: bool) -> bytes:
        asked.append(path)
        return b'clip'

    server: Any = SimpleNamespace(library=ios_gate.Server.library, call=call)
    assert ios_gate.Server.clip_sha256(server, 'family', 'a1') == digest(b'clip')
    assert asked == ['/curation/projects/family/library/phone/photos/a1/members/motion']


def seed_with(tmp_path: Path, photos: int) -> SimpleNamespace:
    """The arguments of a run whose first folder holds ``photos`` files named ``IMG_*``, one of them a Live Photo,
    beside a Live Photo and a film of other names."""
    first = tmp_path / 'seed' / 'ios_first'
    first.mkdir(parents=True)
    for number in range(photos):
        (first / f'IMG_{number:03}.jpg').write_bytes(b'photo')
    for other in ('IMG_000.mov', 'LIVE_0.jpg', 'CLIP_1.mp4'):
        (first / other).write_bytes(b'other')
    return SimpleNamespace(
        udid='sim',
        products=str(tmp_path / 'products'),
        old_products=None,
        seed=str(tmp_path / 'seed'),
        out=str(tmp_path / 'out'),
    )


def test_a_seed_with_too_few_photos_is_refused_before_anything_is_made(tmp_path: Path) -> None:
    given = seed_with(tmp_path, 12)
    with pytest.raises(SystemExit, match=r'12 photos named IMG_\*.*at least 13'):
        ios_gate.IosGate(given, server=None)
    assert not Path(given.out).exists()


def test_a_seed_with_thirteen_photos_is_taken(tmp_path: Path) -> None:
    assert ios_gate.IosGate(seed_with(tmp_path, 13), server=None).seed.name == 'seed'
