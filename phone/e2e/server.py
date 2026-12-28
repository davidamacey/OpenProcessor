"""The person at the computer, for the phone apps' end-to-end runs against a real server.

A run needs a signed-in owner beside the phone: someone makes a library, shows a pairing code, approves the phone,
trashes a photo, forgets a phone and says what the library holds. The run happens on the Mac build host, which has a
bare Python 3.9, so this uses the standard library only (the Linux kit, scripts/bench/phone_eval.py, needs httpx).

The account comes from a small JSON file, never from an argument: ``{"base_url", "email", "password", "ca"}`` (``ca``
is the file name of the server's certificate authority beside it). Test stacks only.
"""

import hashlib
import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


COOKIE = '__Host-op_session'
TIMEOUT_S = 60
WAIT_S = 120
# How long a read waits, in all, for a server that answers 503 with Retry-After.
BUSY_WAIT_S = 60


class RefusedError(RuntimeError):
    """The server answered a call with something other than success."""

    def __init__(self, status, what, body, retry_after=None):
        super().__init__(f'{what} answered {status}: {body[:300]}')
        self.status = status
        # seconds a 503 asked the caller to wait, else None
        self.retry_after = retry_after


class Server:
    def __init__(self, account_file):
        path = Path(account_file)
        account = json.loads(path.read_text())
        self.base = account['base_url'].rstrip('/')
        self._email, self._password = account['email'], account['password']
        self._tls = ssl.create_default_context(cafile=str(path.parent / account['ca']))
        self._cookie = None

    def call(self, method, path, body=None, query=None, raw=False):
        """One call. A read the server is too busy for is asked again after its Retry-After, as the app does;
        a write is sent once. The rule of frontend/e2e/fixtures/busy_reads.py, written again here because
        these gates run on the Mac build host, which gets phone/ and not frontend/."""
        deadline = time.monotonic() + BUSY_WAIT_S
        while True:
            try:
                return self._call_once(method, path, body, query, raw)
            except RefusedError as error:
                wait = error.retry_after
                if method != 'GET' or wait is None or time.monotonic() + wait > deadline:
                    raise
                time.sleep(wait)

    def _call_once(self, method, path, body, query, raw):
        url = self.base + path + ('?' + urllib.parse.urlencode(query) if query else '')
        headers = {'Origin': self.base, 'Content-Type': 'application/json'}
        if self._cookie:
            headers['Cookie'] = f'{COOKIE}={self._cookie}'
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S, context=self._tls) as answer:  # nosec B310  the https address of the test server
                for header in answer.headers.get_all('set-cookie') or []:
                    name, _, value = header.split(';', 1)[0].partition('=')
                    if name == COOKIE:
                        self._cookie = value
                content = answer.read()
        except urllib.error.HTTPError as error:
            after = error.headers.get('Retry-After', '')
            raise RefusedError(
                error.code,
                f'{method} {path}',
                error.read().decode(errors='replace'),
                max(float(after), 0.1) if error.code == 503 and after.isdigit() else None,
            ) from error
        if raw:
            return content
        return json.loads(content) if content else None

    def sign_in(self):
        self.call(
            'POST', '/curation/auth/login', {'email': self._email, 'password': self._password}
        )

    def step_up(self):
        self.call('POST', '/curation/auth/reauth', {'password': self._password})

    # --- libraries and phones

    def make_library(self, slug, name):
        """A new library, ready to take photos."""
        self.call(
            'POST', '/curation/projects', {'slug': slug, 'display_name': name, 'kind': 'library'}
        )
        self.wait(lambda: self.devices(slug) is not None, f'library {slug} to be ready')

    def scan_code(self, slug):
        """(pairing id, the text of the QR code the Phones page draws)."""
        self.step_up()
        started = self.call('POST', '/curation/account/devices/pairings', {'project': slug})
        connect = self.call('GET', self.library(slug) + '/phone/connect')
        code = {
            'server_url': connect['server_url'],
            'library': connect['library'],
            'pairing': started['code'],
        }
        if connect.get('pin'):
            code['pin'] = connect['pin']
        return started['pairing_id'], json.dumps(code)

    def approve(self, pairing_id):
        """Waits for the phone to claim the code, then approves it; answers the name the phone gave."""
        path = f'/curation/account/devices/pairings/{pairing_id}'
        seen = self.wait(lambda: self._claimed(path), 'the phone to claim the code')
        self.call('POST', path + '/approve')
        return seen['device_name']

    def _claimed(self, path):
        pairing = self.call('GET', path)
        if pairing['state'] in ('denied', 'expired'):
            raise RuntimeError(f'the pairing is {pairing["state"]}')
        return pairing if pairing['state'] == 'waiting' else None

    @staticmethod
    def library(slug):
        return f'/curation/projects/{slug}/library'

    def devices(self, slug):
        try:
            return self.call('GET', self.library(slug) + '/phone/devices')['devices']
        except RefusedError as error:
            if error.status in (404, 409):
                return None
            raise

    def forget(self, slug, device_id):
        self.call('DELETE', f'{self.library(slug)}/phone/devices/{device_id}')

    # --- what the library holds

    def _paged(self, path, name, query=None):
        rows, cursor = [], None
        while True:
            page = self.call(
                'GET',
                path,
                query={**(query or {}), 'limit': 200, **({'cursor': cursor} if cursor else {})},
            )
            rows += page[name]
            cursor = page.get('next_cursor')
            if not cursor:
                return rows

    def photos(self, slug):
        """Every photo and video of the timeline, by image id."""
        base = self.library(slug)
        buckets = self.call('GET', base + '/timeline/buckets')
        keys = [b['key'] for b in buckets['buckets']]
        if buckets.get('undated_count') and 'undated' not in keys:
            keys.append('undated')
        found = {}
        for key in keys:
            query = {'bucket': key, 'collapse_stacks': 'false'}
            for tile in self._paged(base + '/timeline/photos', 'photos', query):
                found[tile['image_id']] = tile
        return found

    def detail(self, slug, image_id):
        return self.call('GET', f'{self.library(slug)}/photos/{image_id}')

    def original_sha256(self, slug, image_id):
        path = f'{self.library(slug)}/phone/photos/{image_id}/original'
        return hashlib.sha256(self.call('GET', path, raw=True)).hexdigest()

    def clip_sha256(self, slug, image_id):
        """SHA-256 of a Live Photo's clip as the library stores it."""
        path = f'{self.library(slug)}/phone/photos/{image_id}/members/motion'
        return hashlib.sha256(self.call('GET', path, raw=True)).hexdigest()

    def originals(self, slug):
        """SHA-256 of every stored original, by image id."""
        return {image_id: self.original_sha256(slug, image_id) for image_id in self.photos(slug)}

    def albums(self, slug):
        """Album title to the ids of its photos (Favorites is not one of them)."""
        base = self.library(slug)
        return {
            album['title']: {
                p['image_id']
                for p in self._paged(f'{base}/albums/{album["album_id"]}/photos', 'photos')
            }
            for album in self._paged(base + '/albums', 'albums')
            if album.get('kind') != 'favourites'
        }

    def trash_count(self, slug):
        """How many photos are in the trash, asked until it is counted: a count that missed its budget answers
        ``total_unknown`` with a total of 0 (the rule of tests/live/_totals.py)."""

        def counted():
            page = self.call(
                'GET', self.library(slug) + '/trash', query={'kind': 'photo', 'limit': 1}
            )
            return None if page.get('total_unknown') else page

        return self.wait(counted, f'the trash of {slug} to be counted', 20, every=0.5)['total']

    def trash(self, slug, image_ids):
        self.call(
            'POST',
            self.library(slug) + '/photos/trash',
            {'selection': {'image_ids': list(image_ids)}},
        )

    def restore(self, slug, image_ids):
        self.call(
            'POST',
            self.library(slug) + '/photos/restore',
            {'selection': {'image_ids': list(image_ids)}},
        )

    @staticmethod
    def wait(ready, what, seconds=WAIT_S, every=2.0):
        """Asks until the answer is true; the wait is bounded and says what it waited for."""
        deadline = time.monotonic() + seconds
        while True:
            answer = ready()
            if answer:
                return answer
            if time.monotonic() > deadline:
                raise TimeoutError(f'waited {seconds} s for {what}')
            time.sleep(every)
