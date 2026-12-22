"""What the two phone gates share: the libraries, the seed's hashes, the approval beside the phone, the run of steps."""

import hashlib
import json
import threading
import time
import traceback
from pathlib import Path


# New libraries for every run: the name of a deleted library cannot be used again.
RUN = time.strftime('%m%d-%H%M%S')
FIRST, SECOND, UPGRADED = f'phone-a-{RUN}', f'phone-b-{RUN}', f'phone-c-{RUN}'
NAMES = {FIRST: f'Phone A {RUN}', SECOND: f'Phone B {RUN}', UPGRADED: f'Phone C {RUN}'}
BACKUP_S = 900


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def hashes(folder):
    """File name to SHA-256 of every seed file under a folder."""
    return {f.name: sha256(f) for f in Path(folder).rglob('*') if f.is_file()}


def expect(what, found, wanted):
    if found != wanted:
        raise AssertionError(f'{what}: {found!r}, expected {wanted!r}')


class PhoneGate:
    """A phone, a server and the steps (methods named ``step_*``, run in the order they are written)."""

    NEEDED = 2  # the first steps every other one stands on: pairing and access to the photos

    def __init__(self, server, seed, out):
        self.server, self.seed, self.out = server, Path(seed), Path(out)
        self.out.mkdir(parents=True, exist_ok=True)

    def note_failure(self, name):
        """What the phone shows when a step failed."""
        raise NotImplementedError

    # --- what several steps do

    def pair_through(self, slug, hand_over):
        """Shows a code on the computer, hands it to the app and approves the phone; answers the name it gave."""
        pairing_id, code = self.server.scan_code(slug)
        answer = {}

        def approve():
            try:
                answer['name'] = self.server.approve(pairing_id)
            except Exception as error:
                answer['error'] = error

        beside = threading.Thread(target=approve)
        beside.start()
        try:
            hand_over(code)
        finally:
            beside.join()
        if 'error' in answer:
            raise answer['error']
        return answer['name']

    def device(self, slug):
        devices = self.server.devices(slug)
        expect(f'phones of {slug}', len(devices), 1)
        return devices[0]

    def settled(self, slug):
        """The phone's row on the server once nothing of it waits or is processed; nothing may have failed."""
        self.server.wait(
            lambda: self.device(slug)['waiting'] == 0 and self.device(slug)['processing'] == 0,
            f'the server to show {slug} settled',
            BACKUP_S,
        )
        row = self.device(slug)
        expect('failed on the server', (row['failed'], row['not_stored']), (0, 0))
        return row

    def agreed(self, slug, backed_up):
        """The Phones page shows the count the phone shows, once the phone reported what it learned last."""
        self.server.wait(
            lambda: self.device(slug)['backed_up'] == backed_up,
            f'the Phones page to show {backed_up} backed up',
            120,
        )
        return backed_up

    def check_held(self, slug, wanted):
        """The library holds exactly these files, byte for byte."""
        held = sorted(self.server.originals(slug).values())
        expect(
            'files the library lacks', [n for n, digest in wanted.items() if digest not in held], []
        )
        expect('photos in the library', len(held), len(wanted))

    def id_of(self, slug, digest):
        return next(i for i, d in self.server.originals(slug).items() if d == digest)

    def has_clip(self, slug, image_id):
        return any(file['role'] == 'motion' for file in self.server.detail(slug, image_id)['files'])

    def favourites(self, slug):
        return {i for i, tile in self.server.photos(slug).items() if tile['favourite']}

    def album_on_the_web(self, slug, title):
        some = sorted(self.server.photos(slug))[:3]
        base = self.server.library(slug)
        album = self.server.call('POST', base + '/albums', {'title': title})
        self.server.call(
            'POST', f'{base}/albums/{album["album_id"]}/photos', {'selection': {'image_ids': some}}
        )

    # --- the run

    def run(self):
        self.server.sign_in()
        for slug, name in NAMES.items():
            self.server.make_library(slug, name)
        results = []
        for name in [n for n in vars(type(self)) if n.startswith('step_')]:
            began = time.monotonic()
            result = {'step': name[5:], 'ok': False}
            try:
                result['facts'] = getattr(self, name)()
                result['ok'] = True
            except Exception as error:
                result['error'] = f'{type(error).__name__}: {error}'
                (self.out / f'{name}.txt').write_text(traceback.format_exc())
                self.note_failure(name)
            result['seconds'] = round(time.monotonic() - began)
            results.append(result)
            (self.out / 'steps.json').write_text(json.dumps(results, indent=1))
            word = 'ok    ' if result['ok'] else 'FAILED'
            print(
                f'{word} {result["step"]} ({result["seconds"]} s) {result.get("error") or result["facts"]}',
                flush=True,
            )
            if len(results) <= self.NEEDED and not result['ok']:
                print(f'stopped: no other step can run without {result["step"]}', flush=True)
                break
        return 0 if all(r['ok'] for r in results) else 1
