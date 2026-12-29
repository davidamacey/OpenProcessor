"""The iPhone app, end to end, on a simulator against a real server. Run by phone/ios/scripts/gate_e2e.sh.

Every step runs one of the person's acts (phone/ios/CropwrightGate) with ``xcodebuild test-without-building`` and then
asks the server what it holds. A step that fails is recorded and the next one runs. Results: ``<out>/steps.json`` and
one line per step.

A simulator uses the Mac's network, so the network loss is the server's: the step prints ``GATE server down`` or ``GATE
server up`` and waits until it is so. Whoever runs the gate stops and starts the test server on those lines.
"""

import argparse
import base64
import json
import subprocess
import sys
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gate import BACKUP_S, FIRST, RUN, SECOND, UPGRADED, PhoneGate, expect, hashes, sha256
from server import RefusedError, Server


APP = 'io.github.davidamacey.cropwright'
ACT_S = 1800
MEDIA_ACTS = ('testLoseTheServerWhileSending', 'testShowTheAppOnePhotoAndOneVideo', 'testPlay')
# The library of the phone that shows the app only a few of its photos; only this gate has one.
LIMITED = f'phone-d-{RUN}'
# The delete-in-the-library step trashes the 13th of the first folder's IMG_* photos by name.
TRASHED_IN_THE_LIBRARY = 12


def check_seed(seed):
    """Refuses a seed with too few photos at the start: the run would else fail an hour in, at that step."""
    stills = {
        f.name
        for f in (Path(seed) / 'ios_first').rglob('IMG_*')
        if f.is_file() and f.suffix != '.mov'
    }
    if len(stills) <= TRASHED_IN_THE_LIBRARY:
        raise SystemExit(
            f'ios gate: {Path(seed) / "ios_first"} holds {len(stills)} photos named IMG_*; '
            f'the steps need at least {TRASHED_IN_THE_LIBRARY + 1}'
        )


class IosGate(PhoneGate):
    def __init__(self, given, server):
        check_seed(given.seed)
        super().__init__(server, given.seed, given.out)
        self.udid, self.products, self.old = given.udid, Path(given.products), given.old_products
        self.held = {}
        self.acts = 0

    # --- the phone

    def simctl(self, *args, check=True):
        return subprocess.run(  # nosec B603 B607  fixed argv list, no shell; the tool is the Mac's own, found on PATH
            ['xcrun', 'simctl', *args], capture_output=True, timeout=300, check=check
        ).stdout

    def act(self, test, products=None, **facts):
        """One act of the person; answers what it wrote."""
        self.acts += 1
        name = f'{self.acts:02d}_{test.rsplit("/", 1)[-1]}'
        report, log = self.out / f'{name}.json', self.out / f'{name}.log'
        given = [
            f'TEST_RUNNER_OP_GATE_{key.upper()}={value}'
            for key, value in {'out': report, **facts}.items()
        ]
        run = next(Path(products or self.products).glob('CropwrightGate_*.xctestrun'))
        command = [
            'env',
            *given,
            'xcodebuild',
            'test-without-building',
            '-xctestrun',
            str(run),
            '-destination',
            f'id={self.udid}',
        ]
        # Else the act's result bundle stays in the build user's own Library folder.
        command += ['-derivedDataPath', str(self.products.parent.parent / 'acts')]
        with log.open('wb') as said:
            done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell; the tool is the Mac's own, found on PATH
                [*command, f'-only-testing:{test}'],
                stdout=said,
                stderr=said,
                timeout=ACT_S,
                check=False,
            )
        if done.returncode:
            lines = [n for n in log.read_text(errors='replace').splitlines() if 'error:' in n]
            raise AssertionError(
                f'{name}: ' + ' | '.join(lines[-3:] or ['no error line; see its log'])
            )
        return json.loads(report.read_text()) if report.exists() else {}

    def walk(self, test, **facts):
        suite = 'PhoneGateMediaSteps' if test in MEDIA_ACTS else 'PhoneGateSteps'
        return self.act(f'CropwrightGateWalk/{suite}/{test}', **facts)

    def add(self, folder):
        """Every photo and video of a folder into the Photos library; a still with a same-named .mov is a Live Photo."""
        files = sorted(f for f in Path(folder).rglob('*') if f.is_file())
        clips = {f.stem: f for f in files if f.suffix == '.mov'}
        for file in files:
            if file.suffix != '.mov':
                self.simctl(
                    'addmedia',
                    self.udid,
                    str(file),
                    *([str(clips[file.stem])] if file.stem in clips else []),
                )
        return {
            name: digest for name, digest in hashes(folder).items() if not name.endswith('.mov')
        }

    def heic(self, photo):
        """The photo as Apple's own encoder writes it, a file of the kind an iPhone takes."""
        folder = self.out / 'heic' / Path(photo).stem
        folder.mkdir(parents=True, exist_ok=True)
        made = folder / (Path(photo).stem + '.heic')
        subprocess.run(  # nosec B603 B607  fixed argv list, no shell; the tool is the Mac's own, found on PATH
            ['sips', '-s', 'format', 'heic', str(photo), '--out', str(made)],
            capture_output=True,
            timeout=60,
            check=True,
        )
        expect('kind of the made file', made.read_bytes()[4:8], b'ftyp')
        return made

    # --- the server

    def note_failure(self, name):
        self.simctl(
            'io', self.udid, 'screenshot', str(self.out / f'FAILED_{name}.png'), check=False
        )

    def pair(self, slug, products=None):
        def hand_over(code):
            payload = base64.b64encode(code.encode()).decode()
            self.act('CropwrightGateHosted/PairingGateTests', products, code=payload)

        return self.pair_through(slug, hand_over)

    def finish(self, slug):
        """Backs up to the end: every file of every photo is backed up, by the phone's count and by the server's."""
        self.walk('testBackUpToTheEnd')
        self.settled(slug)
        shown = self.walk('testReadTheCounts')
        expect('waiting and failed on the phone', (shown['waiting'], shown['failed']), (0, 0))
        expect(
            'files backed up',
            self.agreed(slug, shown['backed_up']),
            self.walk('testCountThePhotos')['files'],
        )

    def reachable(self, wanted):
        word = 'up' if wanted else 'down'
        print(f'GATE server {word}', flush=True)

        def answers():
            try:
                self.server.call('GET', '/curation/auth/status')
            except RefusedError as error:
                return error.status < 500
            except (urllib.error.URLError, OSError):
                return False
            return True

        self.server.wait(lambda: answers() == wanted, f'the server to be {word}', 240)

    def lose_the_server_while_sending(self, slug, total):
        """Takes the server away once the phone sends, and ends the app before the server is back. Fails when every
        file was through by then: such a run says nothing about a transfer that was cut."""
        signals = self.out / 'server_loss'
        signals.mkdir(parents=True, exist_ok=True)
        sending, gone = signals / 'sending', signals / 'gone'
        for old in (sending, gone):
            if old.exists():
                old.unlink()
        with ThreadPoolExecutor(1) as beside:
            act = beside.submit(self.walk, 'testLoseTheServerWhileSending', signals=signals)
            self.server.wait(
                lambda: act.done() or sending.exists(), 'the phone to send a file', 600, every=0.2
            )
            if not sending.exists():
                act.result()
                raise AssertionError('the phone never said that it was sending')
            held = len(self.server.photos(slug))
            try:
                self.reachable(False)
                gone.touch()
                seen = act.result()
            finally:
                self.reachable(True)
        if held >= total or seen['waiting'] < 1:
            raise AssertionError(
                f'no transfer was cut: the library held {held} of {total} and {seen["waiting"]} files waited on the '
                'phone when the server was gone; the seed needs a larger film'
            )
        return {
            'in_library': held,
            'waiting_on_the_phone': seen['waiting'],
            'said': seen['sending'],
        }

    # --- the steps, in order

    def step_pairing(self):
        self.walk('testStartWithNoPhotos')
        self.held = self.add(self.seed / 'ios_first')
        name = self.pair(FIRST)
        row = self.device(FIRST)
        expect('name on the Phones page', row['name'], name)
        return {'phone': name, 'app_version': row['app_version'], 'platform': row['platform']}

    def step_photo_access(self):
        self.walk('testAllowPhotoAccess')
        return {}

    def step_first_backup_with_kills_and_server_loss(self):
        """A first run whose server goes away while files are on their way, where the app is ended too; then the app
        ended twice more, the server gone once more, and to the end."""
        cut = self.lose_the_server_while_sending(FIRST, len(self.held))
        seen = []
        for seconds in (6, 10):
            self.walk('testBackUpAndEndTheApp', seconds=seconds)
            seen.append(len(self.server.photos(FIRST)))
        self.reachable(False)
        try:
            said = self.walk('testWhatTheBackupTabSays')
        finally:
            self.reachable(True)
        self.finish(FIRST)
        self.check_held(FIRST, self.held)
        return {
            'files': len(self.held),
            'cut': cut,
            'in_library_at_each_stop': seen,
            'without_the_server': said['words'][:14],
        }

    def step_live_photos(self):
        """A Live Photo is one photo and its clip, byte for byte."""
        clips = list((self.seed / 'ios_first').rglob('*.mov'))
        if not clips:
            raise AssertionError('the seed has no Live Photo')
        for clip in clips:
            image_id = self.id_of_live_photo(clip)
            self.server.wait(
                lambda i=image_id: self.has_clip(FIRST, i), f'the clip {clip.name}', 180
            )
            expect(
                f'SHA-256 of {clip.name}', self.server.clip_sha256(FIRST, image_id), sha256(clip)
            )
        return {'live_photos': len(clips)}

    def id_of_live_photo(self, clip):
        still = next(n for n in self.held if n.startswith(clip.stem + '.'))
        return self.id_of(FIRST, self.held[still])

    def step_play_a_video_and_a_live_photo(self):
        """The library's own copy moves on the screen, not only its Play button."""
        clip = min((self.seed / 'ios_first').rglob('*.mov'))
        played = {
            'video': self.id_of(FIRST, self.held['CLIP_1.mp4']),
            'live': self.id_of_live_photo(clip),
        }
        return {
            kind: self.walk('testPlay', photo=image_id, kind=kind)
            for kind, image_id in played.items()
        }

    def step_second_run_sends_nothing(self):
        self.finish(FIRST)
        self.check_held(FIRST, self.held)
        return {}

    def step_a_new_photo_while_paired(self):
        """A photo taken after the first backup, a HEIC file as an iPhone takes it, is sent by the pairing there is."""
        phone = self.device(FIRST)['device_id']
        photo = self.heic(min((self.seed / 'upgrade_later').rglob('*.jpg')))
        self.held.update(self.add(photo.parent))
        self.finish(FIRST)
        self.check_held(FIRST, self.held)
        expect('the same phone', self.device(FIRST)['device_id'], phone)
        return {'photo': photo.name}

    def step_favourite_and_edit(self):
        """A heart and an edit made in Photos reach the library; the original stays as it was."""
        oldest = self.id_of(FIRST, self.held[min(n for n in self.held if n.startswith('IMG_'))])
        self.walk('testHeartTheOldestPhotoInPhotos')
        self.walk('testEditTheOldestPhoto')
        self.finish(FIRST)
        self.check_held(FIRST, self.held)
        tile = self.server.photos(FIRST)[oldest]
        expect('favorite in the library', tile['favourite'], True)
        files = self.server.wait(
            lambda: 'edited' in json.dumps(self.server.detail(FIRST, oldest)['files']),
            'the edit in the library',
            180,
        )
        return {'edit': files}

    def step_albums_and_favourites_on_the_phone(self):
        self.album_on_the_web(FIRST, 'Made on the web')
        self.walk('testBrowse', album='Made on the web')
        before = self.favourites(FIRST)
        self.walk('testHeartAPhoto')
        changed = self.server.wait(
            lambda: self.favourites(FIRST) ^ before,
            'the heart to reach the library',
        )
        return {'hearts_changed': len(changed)}

    def step_offline_browsing(self):
        self.reachable(False)
        try:
            self.walk('testBrowse', album='Made on the web')
        finally:
            self.reachable(True)
        return {}

    def step_pause(self):
        self.walk('testPauseSurvivesALaunchAndResumes')
        return {}

    def step_delete_on_the_phone(self):
        self.walk('testChooseSevenDaysAndBothDeleteSwitches')
        self.walk('testDeleteTheOldestPhotos', count=2)
        self.walk('testBackUpAndEndTheApp', seconds=20)
        expect('in the trash before the person decides', self.server.trash_count(FIRST), 0)
        self.walk('testMoveTheDeletedToTheTrash', undo=1)
        expect('in the trash after Undo', self.server.trash_count(FIRST), 0)
        # Undo is an answer: those two are not offered again, so two others go for good.
        self.walk('testDeleteTheOldestPhotos', count=2)
        self.walk('testBackUpAndEndTheApp', seconds=20)
        self.walk('testMoveTheDeletedToTheTrash')
        expect('in the trash', self.server.trash_count(FIRST), 2)
        return {}

    def step_delete_in_the_library(self):
        name = sorted(n for n in self.held if n.startswith('IMG_'))[TRASHED_IN_THE_LIBRARY]
        before = self.walk('testCountThePhotos')['photos']
        self.server.trash(FIRST, [self.id_of(FIRST, self.held[name])])
        self.walk('testDeleteHereWhatTheLibraryTrashed')
        expect('photos on the phone', self.walk('testCountThePhotos')['photos'], before - 1)
        return {}

    def step_free_up_space(self):
        held = len(self.server.photos(FIRST))
        before = self.walk('testCountThePhotos')['photos']
        offered = self.walk('testFreeUpSpace')['offered']
        after = self.walk('testCountThePhotos')['photos']
        expect('photos on the phone', after, before - offered)
        expect('photos in the library', len(self.server.photos(FIRST)), held)
        self.walk('testBackUpAndEndTheApp', seconds=15)
        self.walk('testNothingToReview')
        return {'offered': offered, 'left_on_the_phone': after}

    def step_change_library_and_back(self):
        held, on_phone = len(self.server.photos(FIRST)), self.walk('testCountThePhotos')['photos']
        self.walk('testChangeLibrary', library=SECOND)
        expect('phones left in the first library', self.server.devices(FIRST), [])
        self.finish(SECOND)
        expect('photos in the second library', len(self.server.photos(SECOND)), on_phone)
        self.walk('testChangeLibrary', library=FIRST)
        self.finish(FIRST)
        expect('photos in the first library', len(self.server.photos(FIRST)), held)
        expect('phones left in the second library', self.server.devices(SECOND), [])
        return {}

    def step_forget_on_the_web_and_connect_again(self):
        held = len(self.server.photos(FIRST))
        self.server.forget(FIRST, self.device(FIRST)['device_id'])
        self.walk('testConnectAgain')
        expect('phones of the library', self.server.devices(FIRST), [])
        new = self.add(self.seed / 'upgrade_later')
        self.pair(FIRST)
        self.finish(FIRST)
        expect('photos in the library', len(self.server.photos(FIRST)), held + len(new))
        return {}

    def step_sign_out(self):
        held, on_phone = len(self.server.photos(FIRST)), self.walk('testCountThePhotos')['photos']
        self.walk('testSignOut')
        expect('phones of the library', self.server.devices(FIRST), [])
        expect('photos in the library', len(self.server.photos(FIRST)), held)
        expect('photos on the phone', self.walk('testCountThePhotos')['photos'], on_phone)
        return {}

    def step_upgrade_from_0_7_0(self):
        """The 0.7.0 app, connected and backed up, is replaced by this one: still connected, nothing stored twice."""
        if not self.old:
            raise AssertionError('no build of the last release was given (--old-products)')
        on_phone = self.walk('testCountThePhotos')['photos']
        self.simctl('uninstall', self.udid, APP)
        self.pair(UPGRADED, self.old)
        self.simctl('privacy', self.udid, 'grant', 'photos', APP)
        old = self.device(UPGRADED)
        self.simctl('launch', self.udid, APP)
        self.server.wait(lambda: self.server.photos(UPGRADED), 'the 0.7.0 app to back up', BACKUP_S)
        self.simctl('terminate', self.udid, APP, check=False)
        some = len(self.server.photos(UPGRADED))
        self.finish(UPGRADED)
        expect('photos in the library', len(self.server.photos(UPGRADED)), on_phone)
        row = self.device(UPGRADED)
        expect('the same phone', row['device_id'], old['device_id'])
        return {
            'from': old['app_version'],
            'to': row['app_version'],
            'stored_before_the_upgrade': some,
        }

    def step_limited_access(self):
        """The person shows the app one photo and one video of three: those two are backed up, and nothing else."""
        self.simctl('uninstall', self.udid, APP)
        self.walk('testStartWithNoPhotos')
        folder = self.out / 'limited'
        folder.mkdir(parents=True, exist_ok=True)
        for photo in sorted((self.seed / 'upgrade_later').rglob('*.jpg'))[:2]:
            made = self.heic(photo)
            made.replace(folder / made.name)
        film = next((self.seed / 'ios_first').rglob('CLIP_1.mp4'))
        (folder / film.name).write_bytes(film.read_bytes())
        on_phone = self.add(folder)
        expect('photos and videos on the phone', self.walk('testCountThePhotos')['photos'], 3)
        self.server.make_library(LIMITED, f'Phone D {RUN}')
        self.pair(LIMITED)
        self.simctl('privacy', self.udid, 'reset', 'photos', APP)
        shown = self.walk('testShowTheAppOnePhotoAndOneVideo')
        expect('waiting and failed on the phone', (shown['waiting'], shown['failed']), (0, 0))
        self.settled(LIMITED)
        stored = self.server.originals(LIMITED)
        names = {digest: name for name, digest in on_phone.items()}
        kinds = sorted(
            Path(names.get(digest, 'not from this phone')).suffix for digest in stored.values()
        )
        expect('kinds of the files in the library', kinds, ['.heic', '.mp4'])
        video = next(i for i, digest in stored.items() if digest == on_phone[film.name])
        return {'frames': self.walk('testPlay', photo=video, kind='video')['frames']}


def main():
    parser = argparse.ArgumentParser()
    for name in ('udid', 'account', 'seed', 'products', 'out'):
        parser.add_argument(f'--{name}', required=True)
    parser.add_argument('--old-products')
    given = parser.parse_args()
    return IosGate(given, Server(given.account)).run()


if __name__ == '__main__':
    sys.exit(main())
