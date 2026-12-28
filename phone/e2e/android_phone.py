"""An Android emulator driven as a person drives a phone: taps on the words on the screen, files, network, kills.

Standard library only, Python 3.9 (the Mac build host). The app must be a debug build: its run log is read through
``run-as``.
"""

import base64
import json
import re
import subprocess
import time
import xml.etree.ElementTree as ET  # nosec B405  the screen dump of the emulator the gate started
from pathlib import Path


APP = 'io.github.davidamacey.cropwright'
RUNNER = f'{APP}.test/androidx.test.runner.AndroidJUnitRunner'
PERMISSIONS = (
    'READ_MEDIA_IMAGES',
    'READ_MEDIA_VIDEO',
    'READ_MEDIA_VISUAL_USER_SELECTED',
    'ACCESS_MEDIA_LOCATION',
    'POST_NOTIFICATIONS',
)
CALL_S = 180
SCREEN_S = 40


class NotOnScreenError(RuntimeError):
    """The words waited for did not appear; the message holds what the screen showed."""


class Phone:
    def __init__(self, serial, shots, reverse=()):
        self.serial = serial
        # ports of this computer that the emulator reaches as its own localhost (adb reverse): how it reaches a
        # server given to it as https://localhost:PORT
        self.reverse = tuple(reverse)
        self.shots = Path(shots)
        self.shots.mkdir(parents=True, exist_ok=True)

    def adb(self, *args, check=True, timeout=CALL_S):
        done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell; the tool is the Mac's own, found on PATH
            ['adb', '-s', self.serial, *args], capture_output=True, timeout=timeout, check=False
        )
        if check and done.returncode:
            said = (done.stdout + done.stderr).decode(errors='replace')[-400:]
            raise RuntimeError(f'adb {" ".join(args)[:120]}: {said}')
        return done.stdout.decode(errors='replace')

    def shell(self, command, check=True, timeout=CALL_S):
        return self.adb('shell', command, check=check, timeout=timeout)

    def connect(self):
        for port in self.reverse:
            self.adb('reverse', f'tcp:{port}', f'tcp:{port}')

    # --- the screen

    def nodes(self):
        """Every node of the screen that has words: (text, enabled, checked, x, y)."""
        for _ in range(6):
            said = self.shell('uiautomator dump /sdcard/ui.xml', check=False)
            if 'dumped' in said:
                try:
                    tree = ET.fromstring(self.adb('exec-out', 'cat', '/sdcard/ui.xml'))  # nosec B314  the screen dump of the emulator the gate started
                except ET.ParseError:
                    continue
                return list(self._worded(tree))
            time.sleep(1)
        return []

    @staticmethod
    def _worded(tree):
        def walk(node, checked, enabled):
            if node.get('checkable') == 'true':
                checked = node.get('checked') == 'true'
            enabled = enabled and node.get('enabled', 'true') == 'true'
            words = node.get('text') or node.get('content-desc')
            if words:
                left, top, right, bottom = map(int, re.findall(r'-?\d+', node.get('bounds')))
                yield words, enabled, checked, (left + right) // 2, (top + bottom) // 2
            for child in node:
                yield from walk(child, checked, enabled)

        yield from walk(tree, None, True)

    def words(self):
        return [n[0] for n in self.nodes()]

    def find(self, pattern, last=False):
        found = [n for n in self.nodes() if n[1] and re.fullmatch(pattern, n[0])]
        return found[-1 if last else 0] if found else None

    def see(self, pattern, seconds=SCREEN_S, last=False):
        """Waits until the words are on the screen (enabled); answers the node."""
        deadline = time.monotonic() + seconds
        while True:
            found = self.find(pattern, last)
            if found:
                return found
            if time.monotonic() > deadline:
                raise NotOnScreenError(
                    f'{pattern!r} not on screen after {seconds} s; it shows {self.words()}'
                )
            time.sleep(1)

    def tap(self, pattern, seconds=SCREEN_S, last=False):
        node = self.see(pattern, seconds, last)
        self.shell(f'input tap {node[3]} {node[4]}')
        time.sleep(1)
        return node[0]

    def scroll(self, down=True):
        start, end = (1700, 700) if down else (700, 1700)
        self.shell(f'input swipe 540 {start} 540 {end} 300')
        time.sleep(1)

    def scroll_to(self, pattern, swipes=6):
        for _ in range(swipes):
            if self.find(pattern):
                return self.see(pattern)
            self.scroll()
        return self.see(pattern, seconds=3)

    def shot(self, name):
        data = subprocess.run(  # nosec B603 B607  fixed argv list, no shell; the tool is the Mac's own, found on PATH
            ['adb', '-s', self.serial, 'exec-out', 'screencap', '-p'],
            capture_output=True,
            timeout=60,
            check=False,
        ).stdout
        (self.shots / f'{name}.png').write_bytes(data)

    # --- the app

    def install(self, *apks):
        for apk in apks:
            self.adb('install', '-r', '-t', str(apk), timeout=600)

    def uninstall(self):
        for package in (f'{APP}.test', APP):
            self.adb('uninstall', package, check=False)

    def grant(self):
        for permission in PERMISSIONS:
            self.shell(f'pm grant {APP} android.permission.{permission}', check=False)

    def start(self):
        self.shell(f'am start -W -n {APP}/.MainActivity')
        time.sleep(3)

    def stop(self):
        self.shell(f'am force-stop {APP}')

    def kill(self):
        """The process dies under the app, as the system does when memory is short: its jobs stay scheduled."""
        self.shell(f'run-as {APP} sh -c "kill -9 $(pidof {APP})"', check=False)

    def open_tab(self, name):
        if not self.find(name):
            self.stop()
            self.start()
        self.tap(name, last=True)

    def pair(self, code):
        """Starts the app with the scanned code; it returns when the phone is approved and shows its tabs."""
        payload = base64.b64encode(code.encode()).decode()
        said = self.shell(
            f'am instrument -w -e class {APP}.PairingGateTest -e payload {payload} {RUNNER}',
            check=False,
        )
        if 'OK (1 test)' not in said:
            raise RuntimeError(said.replace(payload, '<code>')[-1500:])

    def run_jobs(self):
        """Has the system start the app's scheduled jobs now (it still refuses one that is not due)."""
        said = self.shell('dumpsys jobscheduler')
        jobs = set(re.findall(rf'JOB (?:(\S+?):|#)\w+/(\d+):[^\n]*{APP}/', said))
        if not jobs:
            raise RuntimeError(
                f'no job of the app is scheduled: {re.findall(rf"JOB .*{APP}.*", said)}'
            )
        for namespace, job in sorted(jobs):
            within = f'-n {namespace} ' if namespace else ''
            self.shell(f'cmd jobscheduler run -f {within}{APP} {job}', check=False)
        return sorted(jobs)

    def clock(self, hours=0):
        """Sets the emulator's clock to this computer's time and some hours more."""
        self.adb('root', check=False)
        self.adb('wait-for-device')
        self.connect()  # a restarted adbd forgets the reversed ports
        self.shell('settings put global auto_time 0')
        self.shell(f'date -u @{int(time.time()) + hours * 3600}')
        time.sleep(2)

    def run_log(self, library):
        said = self.adb(
            'exec-out',
            'run-as',
            APP,
            'cat',
            f'files/cropwright/{library}/run_log.json',
            check=False,
        )
        try:
            return json.loads(said)
        except ValueError:
            return {}

    # --- files and network

    def push(self, folder):
        """Copies folder/<album>/<file> into DCIM, with the file's own time, and has the media store read it."""
        for file in sorted(Path(folder).rglob('*')):
            if file.is_file():
                album = file.parent.name
                self.shell(f'mkdir -p /sdcard/DCIM/{album}')
                self.adb('push', str(file), f'/sdcard/DCIM/{album}/{file.name}', timeout=900)
        self.scan()

    def scan(self):
        self.shell(
            'content call --uri content://media/ --method scan_volume --arg external_primary'
        )
        time.sleep(2)

    def remove(self, *names):
        for name in names:
            self.shell(f"find /sdcard/DCIM -name '{name}' -delete")
        self.scan()

    def media(self):
        """Display name to (kind, media id) of every photo and video that is not in the trash."""
        found = {}
        for kind in ('images', 'video'):
            said = self.shell(
                f'content query --uri content://media/external/{kind}/media --projection _id:_display_name'
            )
            for media_id, name in re.findall(r'_id=(\d+), _display_name=([^,\s]+)', said):
                found[name] = (kind, media_id)
        return found

    def favourite(self, name):
        kind, media_id = self.media()[name]
        self.shell(
            f'content update --uri content://media/external/{kind}/media/{media_id} --bind is_favorite:i:1'
        )

    def network(self, on):
        word = 'enable' if on else 'disable'
        self.shell(f'svc wifi {word}; svc data {word}')
        # a reversed port needs no network: without this the server stays in reach of a phone that is offline
        if on:
            self.connect()
        elif self.reverse:
            self.adb('reverse', '--remove-all')
        time.sleep(3)
