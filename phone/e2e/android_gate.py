"""The Android app, end to end, on an emulator against a real server. Run by phone/android/scripts/gate_e2e.sh.

Every step drives the app through its screen and then asks the server what it holds. A step that fails is recorded
with what the screen showed and the next one runs. Results: ``<out>/steps.json`` and one line per step.
"""

import argparse
import re
import sys
import time
from pathlib import Path

from android_phone import NotOnScreenError, Phone
from gate import BACKUP_S, FIRST, NAMES, SECOND, UPGRADED, PhoneGate, expect, hashes
from server import Server


class AndroidGate(PhoneGate):
    def __init__(self, phone, server, seed, builds, out):
        super().__init__(server, seed, out)
        self.phone, self.builds = phone, Path(builds)
        self.on_phone = {}

    # --- what several steps do

    def note_failure(self, name):
        (self.out / f'{name}.screen.txt').write_text('\n'.join(self.phone.words()))
        self.phone.shot(f'FAILED_{name}')
        (self.out / f'{name}.logcat.txt').write_text(
            self.phone.adb('logcat', '-d', '-t', '1500', check=False)
        )

    def pair(self, slug):
        return self.pair_through(slug, self.phone.pair)

    def press_back_up_now(self):
        self.phone.start()
        self.phone.open_tab('Backup')
        self.phone.tap('Back up now')

    def finish_backup(self, slug, seconds=BACKUP_S):
        """Waits for the app's own words, then checks its counts against the server's row for this phone. The app
        learns by itself that the server finished: nothing is pressed after the run."""
        self.phone.see('Everything is backed up', seconds)
        self.settled(slug)
        self.server.wait(
            lambda: self.count(self.phone.words(), 'Processing') == 0,
            'the phone to see its photos processed',
            300,
        )
        words = self.phone.words()
        shown = {
            name: self.count(words, name)
            for name in ('Backed up', 'Processing', 'Waiting', 'Failed')
        }
        expect(
            'counts on the phone',
            (shown['Processing'], shown['Waiting'], shown['Failed']),
            (0, 0, 0),
        )
        return self.agreed(slug, shown['Backed up'])

    @staticmethod
    def count(words, name, beside=-1):
        """The number above a count's name (``beside=1``: after it, in a row)."""
        number = words[words.index(name) + beside]
        if not re.fullmatch(r'[\d,]+', number):
            raise AssertionError(f'no number beside {name!r}: {words}')
        return int(number.replace(',', ''))

    # --- the steps, in order

    def step_pairing(self):
        self.phone.uninstall()
        self.phone.install(self.builds / 'new/app.apk', self.builds / 'new/test.apk')
        self.phone.push(self.seed / 'first')
        self.on_phone = hashes(self.seed / 'first')
        name = self.pair(FIRST)
        self.phone.start()
        self.phone.see('Backup')
        row = self.device(FIRST)
        expect('name on the Phones page', row['name'], name)
        return {'phone': name, 'app_version': row['app_version'], 'platform': row['platform']}

    def step_photo_access(self):
        """The app asks for the photos itself; the person answers in the system's dialogs."""
        self.phone.start()
        self.phone.open_tab('Backup')
        self.phone.see('Allow access to your photos')
        self.phone.shot('access')
        self.phone.tap('Allow access')
        self.phone.tap('Allow all')
        self.phone.see('Back up now')
        return {}

    def step_first_backup_with_kills_and_network_loss(self):
        """A first run with a film of 0.9 GB, stopped twice by force, killed once, and cut from the network once."""
        self.phone.grant()
        self.phone.favourite('TRIP_000.jpg')
        total, seen = len(self.on_phone), []
        self.press_back_up_now()
        self.phone.shot('running')
        for wait_s in (4, 6):
            time.sleep(wait_s)
            self.phone.stop()
            seen.append(len(self.server.photos(FIRST)))
            self.press_back_up_now()
        time.sleep(5)
        self.phone.network(False)
        try:
            cut_at = len(self.server.photos(FIRST))
            self.phone.open_tab('Backup')
            self.phone.shot('no_network')
            # An upload cut in the middle ends after a minute without a byte.
            cut = time.monotonic()
            reason = self.phone.see('No network|Waiting for Wi-Fi', 200)[0]
            noticed = round(time.monotonic() - cut)
        finally:
            self.phone.network(True)
        time.sleep(8)
        self.phone.kill()
        time.sleep(2)
        self.phone.start()
        self.phone.open_tab('Backup')
        button = self.phone.find('Back up now')
        resumed = button is None
        if button and not self.phone.find('Everything is backed up'):
            self.phone.tap('Back up now')
        backed_up = self.finish_backup(FIRST)
        self.phone.shot('finished')
        expect('backed up', backed_up, total)
        self.check_held(FIRST, self.on_phone)
        return {
            'files': total,
            'in_library_at_each_stop': seen,
            'at_network_loss': cut_at,
            'reason_shown_without_network': reason,
            'seconds_until_it_said_so': noticed,
            'went_on_by_itself_after_the_kill': resumed,
        }

    def step_large_file(self):
        """The film is one video of its full length, byte for byte (checked with the rest), and is a video."""
        film = self.id_of(FIRST, self.on_phone['BIGFILM_1.mp4'])
        detail = self.server.detail(FIRST, film)
        expect('kind', detail['media_kind'], 'video')
        return {'bytes': detail['file_size_bytes'], 'name': detail['file_name']}

    def step_motion_photos(self):
        """A motion photo is one photo and its clip."""
        for name in ('MOTION_000MP.jpg', 'MOTION_001MP.jpg'):
            image_id = self.id_of(FIRST, self.on_phone[name])
            self.server.wait(lambda i=image_id: self.has_clip(FIRST, i), f'the clip of {name}', 180)
        return {}

    def step_favourite_and_folders(self):
        """The heart on the phone is a favorite in the library."""
        image_id = self.id_of(FIRST, self.on_phone['TRIP_000.jpg'])
        tile = self.server.photos(FIRST)[image_id]
        expect('favorite in the library', tile['favourite'], True)
        return {'albums': {name: len(ids) for name, ids in self.server.albums(FIRST).items()}}

    def step_second_run_sends_nothing(self):
        before = self.phone.run_log(FIRST).get('user_initiated_runs', 0)
        self.press_back_up_now()
        self.server.wait(
            lambda: self.phone.run_log(FIRST).get('user_initiated_runs', 0) > before,
            'the second run to end',
            300,
        )
        sent = self.phone.run_log(FIRST)['last_run_bytes']
        expect('bytes sent by a run with nothing new', sent, 0)
        self.check_held(FIRST, self.on_phone)
        return {'bytes': sent}

    def step_edited_photo(self):
        """A photo edited in place on the phone is sent again and the library holds the edit."""
        edited = hashes(self.seed / 'edited')
        self.phone.push(self.seed / 'edited')
        self.press_back_up_now()
        time.sleep(5)
        backed_up = self.finish_backup(FIRST)
        held = self.server.originals(FIRST).values()
        for name, digest in edited.items():
            if digest not in held:
                raise AssertionError(f'the edit of {name} is not in the library')
        before = self.on_phone[next(iter(edited))]
        self.on_phone.update(edited)
        expect('backed up', backed_up, len(self.on_phone))
        return {'the_photo_before_the_edit_is_kept': before in held, 'photos': len(held)}

    def step_new_photos_in_the_background(self):
        """New photos go up with the job the system starts, seven hours later and with nobody pressing anything."""
        self.phone.push(self.seed / 'later')
        new = hashes(self.seed / 'later')
        self.on_phone.update(new)
        before = self.phone.run_log(FIRST).get('periodic_runs', 0)
        self.phone.clock(hours=7)
        try:
            jobs = self.phone.run_jobs()
            self.server.wait(
                lambda: self.phone.run_log(FIRST).get('periodic_runs', 0) > before,
                f'the job to run ({jobs})',
                300,
            )
        finally:
            self.phone.clock()
        self.phone.start()
        self.phone.open_tab('Backup')
        expect('backed up', self.finish_backup(FIRST), len(self.on_phone))
        held = self.server.originals(FIRST).values()
        expect('new photos the library lacks', [n for n, d in new.items() if d not in held], [])
        return self.phone.run_log(FIRST)

    def step_albums_and_favourites_on_the_phone(self):
        """An album made on the web shows on the phone; a heart set in the app reaches the library."""
        self.album_on_the_web(FIRST, 'Made on the web')
        self.phone.stop()
        self.phone.start()
        self.phone.open_tab('Albums')
        self.phone.see('Made on the web', 90)
        self.phone.see('Favorites')
        self.phone.shot('albums')
        self.phone.tap('Made on the web')
        time.sleep(4)
        self.phone.shot('album')
        self.phone.stop()
        self.phone.start()
        before = self.favourites(FIRST)
        self.open_first_photo()
        self.phone.shot('viewer')
        self.phone.tap('Add to favorites')
        self.phone.see('Remove from favorites')
        added = self.server.wait(
            lambda: self.favourites(FIRST) - before,
            'the heart to reach the library',
        )
        return {'favorites_added': len(added)}

    def open_first_photo(self):
        """Opens a photo of the timeline by its place on the screen (its description is the library's own words)."""
        self.phone.open_tab('Photos')
        time.sleep(3)
        for y in (520, 700, 900):
            self.phone.shell(f'input tap 160 {y}')
            time.sleep(3)
            if self.phone.find('Close the viewer'):
                return
        raise NotOnScreenError(f'no photo opened; the screen shows {self.phone.words()}')

    def step_offline_browsing(self):
        """Without a network: the timeline, the albums and a photo opened before, and a plain word about the backup."""
        self.phone.stop()
        self.phone.start()
        self.open_first_photo()
        time.sleep(5)
        self.phone.network(False)
        try:
            self.phone.stop()
            self.phone.start()
            self.phone.open_tab('Photos')
            time.sleep(3)
            self.phone.shot('offline_timeline')
            self.open_first_photo()
            time.sleep(3)
            self.phone.shot('offline_viewer')
            self.phone.tap('Close the viewer')
            self.phone.open_tab('Albums')
            self.phone.see('Made on the web')
            self.phone.open_tab('Backup')
            self.phone.see('Everything is backed up')
            self.phone.shot('offline_backup')
        finally:
            self.phone.network(True)
        return {}

    def step_pause(self):
        self.phone.start()
        self.phone.open_tab('Backup')
        self.phone.tap('Pause backup')
        self.phone.see('Paused')
        self.phone.stop()
        self.phone.start()
        self.phone.open_tab('Backup')
        self.phone.see('Paused')
        self.phone.tap('Resume backup')
        self.phone.see('Back up now')
        return {}

    def open_deleting(self):
        self.phone.start()
        self.phone.open_tab('Backup')
        self.phone.scroll_to('Deleting')
        self.phone.tap('Deleting')
        self.phone.see('Deleting here deletes in the library')

    def step_delete_on_the_phone(self):
        """Two photos deleted on the phone go to the library's trash when the person says so, and stay on Undo."""
        gone = ('TRIP_001.jpg', 'TRIP_002.jpg')
        self.phone.remove(*gone)
        for name in gone:
            self.on_phone.pop(name)
        runs = self.phone.run_log(FIRST).get('user_initiated_runs', 0)
        self.press_back_up_now()
        self.server.wait(
            lambda: self.phone.run_log(FIRST).get('user_initiated_runs', 0) > runs,
            'the run that sees the deletion',
            300,
        )
        expect('in the trash before the person decides', self.server.trash_count(FIRST), 0)
        self.open_deleting()
        self.phone.tap('Deleting here deletes in the library')
        self.phone.tap("Move 2 photos to the library's trash")
        self.phone.see("Move these 2 photos to the server's trash too\\?")
        self.phone.shot('delete_up')
        self.phone.tap("Move 2 photos to the library's trash", last=True)
        self.phone.see("Moved 2 photos to the library's trash\\.")
        expect('in the trash', self.server.trash_count(FIRST), 2)
        self.phone.tap('Undo')
        self.phone.see('Restored 2 photos in the library\\.')
        expect('in the trash after Undo', self.server.trash_count(FIRST), 0)
        # The person changed their mind: the photos stay in the library and are not offered again.
        expect(
            'offered again after Undo',
            self.phone.find("Move 2 photos to the library's trash"),
            None,
        )
        return {}

    def step_delete_in_the_library(self):
        """A photo trashed on the web is offered for deletion on the phone, and goes only after two questions."""
        name = 'TRIP_003.jpg'
        self.server.trash(FIRST, [self.id_of(FIRST, self.on_phone[name])])
        self.phone.stop()
        self.phone.start()
        self.phone.open_tab('Photos')
        time.sleep(8)
        self.open_deleting()
        self.phone.tap('Deleting in the library offers deleting here')
        self.phone.see('Deleted in the library', 60)
        expect('still on the phone', name in self.phone.media(), True)
        self.phone.tap('Delete 1 photo from this phone')
        self.phone.shot('delete_down')
        self.phone.tap('Delete 1 photo from this phone|Delete 1 photo', last=True)
        self.phone.tap('Allow|Move to trash')
        self.phone.see('Deleted 1 photo from this phone\\.')
        expect('still on the phone', name in self.phone.media(), False)
        self.on_phone.pop(name)
        return {}

    def step_free_up_space(self):
        """Old photos the server proves leave the phone; new ones stay; the library keeps everything."""
        held = len(self.server.photos(FIRST))
        self.free_up_after('Never')
        self.phone.see('Freeing up space is off')
        self.free_up_after('7 days')
        offer = self.phone.see('Free up [0-9].*', 120)[0]
        offered = self.count(self.phone.words(), 'Photos', beside=1)
        self.phone.shot('free_up')
        self.phone.tap('Free up [0-9].*')
        self.phone.see('Delete [0-9]+ photos? from this phone')
        self.phone.tap('Delete [0-9]+ photos?', last=True)
        self.phone.tap('Allow|Move to trash', 60)
        self.phone.see('Space freed', 120)
        self.phone.shot('space_freed')
        left = sorted(self.phone.media())
        expect('photos in the library', len(self.server.photos(FIRST)), held)
        expect('left on the phone', left, ['NEW_000.jpg', 'NEW_001.jpg', 'NEW_002.jpg'])
        expect('offered', offered, len(self.on_phone) - 3)
        self.on_phone = {name: self.on_phone[name] for name in left}
        self.phone.tap('Back')
        self.press_back_up_now()
        time.sleep(8)
        self.open_deleting()
        self.phone.see('Nothing to review\\..*')
        return {'offered': offered, 'offer': offer}

    def free_up_after(self, choice):
        """Chooses the age in Settings and opens the Free up space page."""
        self.phone.stop()
        self.phone.start()
        self.phone.open_tab('Settings')
        self.phone.scroll_to('Free up space after')
        self.phone.tap('Free up space after')
        self.phone.tap(choice)
        self.phone.open_tab('Backup')
        self.phone.scroll_to('Free up space')
        self.phone.tap('Free up space')

    def step_change_library(self):
        """The phone leaves the first library and backs up into the second without signing in again."""
        held = len(self.server.photos(FIRST))
        self.phone.start()
        self.phone.open_tab('Settings')
        self.phone.scroll_to('Change library')
        self.phone.tap('Change library')
        self.phone.see('Change library\\?')
        self.phone.tap('Change library', last=True)
        self.phone.see('Back up into', 60)
        self.phone.scroll_to(NAMES[SECOND])
        self.phone.shot('choose_library')
        self.phone.tap(NAMES[SECOND])
        self.phone.see('Backup', 60)
        expect('phones left in the first library', self.server.devices(FIRST), [])
        self.press_back_up_now()
        time.sleep(3)
        expect('backed up', self.finish_backup(SECOND), len(self.on_phone))
        self.check_held(SECOND, self.on_phone)
        expect('photos in the first library', len(self.server.photos(FIRST)), held)
        return {}

    def step_change_back(self):
        """Back to the first library: what it holds already is recognised, nothing is stored twice."""
        held = len(self.server.photos(FIRST))
        self.phone.start()
        self.phone.open_tab('Settings')
        self.phone.scroll_to('Change library')
        self.phone.tap('Change library')
        self.phone.tap('Change library', last=True)
        self.phone.see('Back up into', 60)
        self.phone.scroll_to(NAMES[FIRST])
        self.phone.tap(NAMES[FIRST])
        self.phone.see('Backup', 60)
        self.press_back_up_now()
        time.sleep(3)
        expect('backed up', self.finish_backup(FIRST), len(self.on_phone))
        expect('photos in the library', len(self.server.photos(FIRST)), held)
        expect('phones of the second library', self.server.devices(SECOND), [])
        return {'bytes_sent': self.phone.run_log(FIRST)['last_run_bytes']}

    def step_forget_on_the_web(self):
        """Forget on the Phones page ends the phone's key: the app says so and stores nothing more."""
        self.server.forget(FIRST, self.device(FIRST)['device_id'])
        held = len(self.server.photos(FIRST))
        self.phone.push(self.seed / 'upgrade_later')
        self.press_back_up_now()
        time.sleep(20)
        self.phone.shot('forgotten')
        words = self.phone.words()
        expect('photos in the library', len(self.server.photos(FIRST)), held)
        expect('phones of the library', self.server.devices(FIRST), [])
        return {'screen': words}

    def sign_out(self):
        self.phone.start()
        self.phone.open_tab('Settings')
        self.phone.scroll_to('Sign out')
        self.phone.tap('Sign out')
        self.phone.see('Sign out of this library\\?')
        self.phone.tap('Sign out', last=True)
        self.phone.see('Scan QR code', 60)

    def step_reconnect_after_forget(self):
        """Sign out of a forgotten phone, pair again, and back up: the photos are recognised."""
        self.sign_out()
        self.on_phone.update(hashes(self.seed / 'upgrade_later'))
        held = len(self.server.photos(FIRST))
        self.pair(FIRST)
        self.press_back_up_now()
        time.sleep(3)
        expect('backed up', self.finish_backup(FIRST), len(self.on_phone))
        expect('photos in the library', len(self.server.photos(FIRST)), held + 3)
        return {}

    def step_sign_out(self):
        """Signing out ends the phone's key and removes it from the Phones page; the photos stay on both sides."""
        held, on_phone = len(self.server.photos(FIRST)), len(self.phone.media())
        self.sign_out()
        self.phone.shot('signed_out')
        expect('phones of the library', self.server.devices(FIRST), [])
        expect('photos in the library', len(self.server.photos(FIRST)), held)
        expect('photos on the phone', len(self.phone.media()), on_phone)
        self.phone.stop()
        self.phone.start()
        self.phone.see('Scan QR code')
        return {}

    def step_upgrade_from_0_7_0(self):
        """The 0.7.0 app, connected and backed up, is replaced by this one: still connected, nothing sent again."""
        self.phone.uninstall()
        self.phone.remove(*self.phone.media())
        self.phone.install(self.builds / 'old/app.apk', self.builds / 'old/test.apk')
        self.phone.push(self.seed / 'upgrade')
        wanted = hashes(self.seed / 'upgrade')
        self.pair(UPGRADED)
        self.phone.grant()
        self.press_back_up_now()
        self.server.wait(
            lambda: len(self.server.photos(UPGRADED)) == len(wanted), 'the 0.7.0 backup', BACKUP_S
        )
        # The 0.7.0 app learns what the server finished only from its next run.
        self.server.wait(
            lambda: self.device(UPGRADED)['last_backup_at'], 'the end of the 0.7.0 run', 180
        )
        self.press_back_up_now()
        self.server.wait(
            lambda: self.device(UPGRADED)['waiting'] == 0, 'the 0.7.0 app to settle', 180
        )
        self.phone.shot('old_app')
        old = self.device(UPGRADED)
        self.phone.install(self.builds / 'new/app.apk')
        self.phone.start()
        self.phone.open_tab('Backup')
        expect(
            'backed up after the upgrade', self.count(self.phone.words(), 'Backed up'), len(wanted)
        )
        self.phone.shot('new_app')
        self.phone.push(self.seed / 'upgrade_later')
        new = hashes(self.seed / 'upgrade_later')
        self.press_back_up_now()
        time.sleep(5)
        expect('backed up', self.finish_backup(UPGRADED), len(wanted) + len(new))
        self.check_held(UPGRADED, {**wanted, **new})
        row = self.device(UPGRADED)
        expect('the same phone', row['device_id'], old['device_id'])
        sent = self.phone.run_log(UPGRADED)['last_run_bytes']
        size = sum(f.stat().st_size for f in (self.seed / 'upgrade_later').rglob('*.jpg'))
        expect('bytes sent after the upgrade', sent, size)
        return {'from': old['app_version'], 'to': row['app_version']}


def main():
    parser = argparse.ArgumentParser()
    for name in ('serial', 'account', 'seed', 'builds', 'out'):
        parser.add_argument(f'--{name}', required=True)
    parser.add_argument('--reverse', type=int, action='append', default=[])
    given = parser.parse_args()
    phone = Phone(given.serial, Path(given.out) / 'shots', given.reverse)
    phone.connect()
    return AndroidGate(phone, Server(given.account), given.seed, given.builds, given.out).run()


if __name__ == '__main__':
    sys.exit(main())
