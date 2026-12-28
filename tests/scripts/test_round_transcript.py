"""The check of tier ``transcript-real`` (``scripts/test/lib/round_transcript.py``) against a fake product API and a
fake OpenTranscribe on one port, with ``docker`` and ``ffmpeg`` stubs: a talking clip ends with cues and a word found
by search, a silent one is skipped, an erase leaves OpenTranscribe answering 404, and the token is printed nowhere."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.release.test_acceptance_run import Fake


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/test/lib/round_transcript.py'
P = '/curation/projects/r3-ot'
TALKING = 'a' * 32
SILENT = 'b' * 32
OT_UUID = '12345678-1234-1234-1234-123456789abc'
TOKEN = 'ot-token-9f8e7d6c5b4a'
SAID = 'THE CUNNING MAN IS AFRAID THAT HIS BREATH WILL BLOW UPON HIS BROTHERS'
VTT = 'WEBVTT\n\n00:00:01.000 --> 00:00:04.000\nSpeaker 1: the cunning man is afraid\n'


def _stub(folder: Path, name: str, body: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text('#!/bin/bash\n' + body)
    path.chmod(0o755)


def _run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        'PATH': f'{tmp_path / "bin"}:/usr/bin:/bin',
        'HOME': str(tmp_path),
        'OP_API_KEY': 'op-key',
        'PYTHONPATH': str(ROOT),
    }
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, timeout=120, check=False, env=env,
    )  # fmt: skip


# ----------------------------------------------------------------------------
# the clips
# ----------------------------------------------------------------------------


def _set_v(tmp_path: Path, *, spoil: bool = False) -> tuple[Path, Path]:
    """A data folder with two speech clips and the manifest that names them."""
    data = tmp_path / 'set_v'
    files = []
    for name, seconds in (('long', 20.0), ('short', 9.0)):
        path = data / f'derived/speech/{name}.mp4'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        files.append(
            {
                'path': f'derived/speech/{name}.mp4',
                'sha256': hashlib.sha256(b'other' if spoil else name.encode()).hexdigest(),
                'facts': {'duration_s': seconds},
                'derive': {'op': 'speech'},
                'transcript': f'{name.upper()} {SAID}',
            }
        )
    files.append({'path': 'x.mp4', 'facts': {'duration_s': 1.0}, 'derive': {'op': 'phone'}})
    manifest = tmp_path / 'video_set_v.json'
    manifest.write_text(json.dumps({'files': files}))
    return data, manifest


def _clips(tmp_path: Path, data: Path, manifest: Path) -> subprocess.CompletedProcess[str]:
    _stub(
        tmp_path / 'bin',
        'ffmpeg',
        f'printf \'%s\\n\' "$*" >> {tmp_path}/ffmpeg.argv\nprintf silent > "${{@: -1}}"\n',
    )
    return _run(
        tmp_path, 'clips', '--set-v', str(data), '--manifest', str(manifest),
        '--out', str(tmp_path / 'clips'), '--truth', str(tmp_path / 'truth.json'),
    )  # fmt: skip


def test_the_shortest_public_speech_clip_and_a_copy_of_it_without_sound(tmp_path):
    proc = _clips(tmp_path, *_set_v(tmp_path))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (tmp_path / 'clips/talking.mp4').read_bytes() == b'short'
    assert (tmp_path / 'clips/silent.mp4').read_bytes() == b'silent'
    argv = (tmp_path / 'ffmpeg.argv').read_text().split()
    assert '-an' in argv
    assert json.loads((tmp_path / 'truth.json').read_text())['transcript'].startswith('SHORT')


def test_a_clip_that_is_not_the_manifest_s_file_is_refused(tmp_path):
    proc = _clips(tmp_path, *_set_v(tmp_path, spoil=True))
    assert proc.returncode != 0
    assert 'sha256' in proc.stdout + proc.stderr


def test_the_repository_s_manifest_has_a_speech_clip_with_its_words():
    files = json.loads((ROOT / 'scripts/datasets/manifests/video_set_v.json').read_text())['files']
    assert any(f.get('derive', {}).get('op') == 'speech' and f.get('transcript') for f in files)


# ----------------------------------------------------------------------------
# the check
# ----------------------------------------------------------------------------


class Stack:
    def __init__(self, **wrong: Any) -> None:
        self.wrong = wrong
        self.erased = False
        self.analysed: list[str] = []
        self.switch = False
        self.ot_asked: list[tuple[str | None, str]] = []

    def routes(self) -> dict:
        def ready(_payload: str):
            state = self.wrong.get('link', 'connected')
            return 200, {'services': {'opentranscribe': {'configured': True, 'state': state}}}

        def settings(_payload: str):
            return 200, {'video_transcript': self.switch, 'revision': 3}

        def patch(payload: str):
            self.switch = json.loads(payload)['video_transcript']
            return 200, {'video_transcript': self.switch, 'revision': 4}

        def analyse(payload: str):
            assert self.switch, 'analysed with transcripts off'
            self.analysed = json.loads(payload)['selection']['image_ids']
            return 202, {'job_id': 'an1'}

        def detail(image_id: str):
            def answer(_payload: str):
                talking = image_id == TALKING
                state = (
                    self.wrong.get('talking_state', 'done')
                    if talking
                    else self.wrong.get('silent_state', 'no_audio')
                )
                captions = [{'source': 'speech', 'caption_id': 'cap1'}] if talking else []
                if not talking and self.wrong.get('silent_has_track'):
                    captions = [{'source': 'speech', 'caption_id': 'cap2'}]
                return 200, {
                    'file_name': 'talking.mp4' if talking else 'silent.mp4',
                    'analysis': {'state': 'done'},
                    'transcript': {'state': state, 'words': state},
                    'captions': captions,
                }

            return answer

        def search(_payload: str, query: dict):
            moment = {'why': self.wrong.get('why', 'caption'), 't_s': self.wrong.get('t_s', 2.0)}
            return 200, {'photos': [{'image_id': TALKING, 'moment': moment}]}

        def trash(_payload: str):
            return 200, {}

        def empty(payload: str):
            if json.loads(payload).get('dry_run'):
                return 200, {'n_items': 1}
            self.erased = True
            return 202, {}

        def ot(_payload: str, _query: dict, headers: Any):
            self.ot_asked.append(
                (headers.get('Authorization'), 'erased' if self.erased else 'kept')
            )
            if self.erased and not self.wrong.get('ot_keeps_it'):
                return 404, {}
            return (404, {}) if self.wrong.get('ot_never_had_it') else (200, {'uuid': OT_UUID})

        return {
            ('GET', '/ready'): (200, ready),
            ('GET', f'{P}/library/settings'): (200, settings),
            ('PATCH', f'{P}/library/settings'): (200, patch),
            ('GET', f'{P}/library/videos'): (
                200,
                {'videos': [{'image_id': TALKING}, {'image_id': SILENT}], 'total': 2},
            ),
            ('POST', f'{P}/library/videos/analyse'): (202, analyse),
            ('GET', f'{P}/library/videos/{TALKING}'): (200, detail(TALKING)),
            ('GET', f'{P}/library/videos/{SILENT}'): (200, detail(SILENT)),
            ('GET', f'{P}/library/videos/{TALKING}/captions/cap1.vtt'): (
                200,
                self.wrong.get('vtt', VTT),
            ),
            ('GET', f'{P}/library/search'): (200, search),
            ('POST', f'{P}/library/photos/trash'): (200, trash),
            ('POST', f'{P}/library/trash/empty'): (200, empty),
            ('GET', f'/api/files/{OT_UUID}'): (200, ot),
        }


def _check(tmp_path: Path, stack: Stack, *, token: str = TOKEN) -> subprocess.CompletedProcess[str]:
    fake = Fake(stack.routes())
    token_file = tmp_path / 'ot.token'
    token_file.write_text(token + '\n')
    truth = tmp_path / 'truth.json'
    truth.write_text(json.dumps({'transcript': SAID}))
    _stub(
        tmp_path / 'bin',
        'docker',
        f'printf \'%s\\n\' "$*" >> {tmp_path}/docker.argv\n[[ $1 == ps ]] && echo pg1 && exit 0\necho {OT_UUID}\n',
    )
    try:
        return _run(
            tmp_path, 'check', '--api', fake.url, '--library', 'r3-ot', '--compose-project', 'op-x',
            '--transcribe-url', fake.url, '--token-file', str(token_file), '--truth', str(truth),
            '--work', str(tmp_path / 'work'), '--timeout', str(stack.wrong.get('timeout', 2)),
            '--poll', '0.05',
        )  # fmt: skip
    finally:
        fake.srv.shutdown()


def _said(proc: subprocess.CompletedProcess[str]) -> str:
    return proc.stdout + proc.stderr


def test_the_whole_path_passes_and_the_token_is_printed_nowhere(tmp_path):
    stack = Stack()
    proc = _check(tmp_path, stack)
    assert proc.returncode == 0, _said(proc)
    assert sorted(stack.analysed) == [TALKING, SILENT]
    assert stack.erased
    assert [kept for _, kept in stack.ot_asked] == ['kept', 'erased']
    assert {auth for auth, _ in stack.ot_asked} == {f'Bearer {TOKEN}'}
    assert TOKEN not in _said(proc)
    argv = (tmp_path / 'docker.argv').read_text()
    assert TOKEN not in argv
    assert f"ph.image_id = '{TALKING}'" in argv
    for path in (tmp_path / 'work').rglob('*'):
        assert path.is_dir() or TOKEN not in path.read_text(errors='replace')


@pytest.mark.parametrize(
    ('wrong', 'says'),
    [
        ({'link': 'refused'}, 'not connected'),
        ({'talking_state': 'failed'}, "transcript is 'failed'"),
        ({'talking_state': 'transcribing'}, "transcript is 'transcribing'"),
        ({'vtt': 'WEBVTT\n'}, 'no cue'),
        ({'vtt': 'WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nhello there\n'}, 'no word that was said'),
        ({'why': 'picture'}, 'search finds none'),
        ({'t_s': 30.0}, 'search finds none'),
        ({'silent_state': 'failed'}, "the silent clip's transcript is 'failed'"),
        ({'silent_state': 'done'}, "the silent clip's transcript is 'done'"),
        ({'silent_has_track': True}, 'has a speech track'),
        ({'ot_never_had_it': True}, 'does not hold the file'),
        ({'ot_keeps_it': True}, 'still answers 200'),
    ],
    ids=[
        'link-refused', 'transcript-failed', 'transcript-never-ends', 'no-cues', 'other-words',
        'found-by-picture-only', 'found-at-another-moment', 'silent-failed', 'silent-transcribed',
        'silent-has-a-track', 'wrong-file-id', 'erase-leaves-it',
    ],
)  # fmt: skip
def test_what_the_tier_must_not_pass(tmp_path, wrong, says):
    proc = _check(tmp_path, Stack(**wrong))
    assert proc.returncode == 1, _said(proc)
    assert says in _said(proc), _said(proc)
    assert TOKEN not in _said(proc)


@pytest.mark.parametrize('token', ['', 'two words', 'line one\nline two'])
def test_a_token_file_that_is_not_one_token_is_refused_without_echoing_it(tmp_path, token):
    proc = _check(tmp_path, Stack(), token=token)
    assert proc.returncode != 0
    assert 'token file' in _said(proc)
    for word in token.split():
        assert word not in _said(proc).replace('token file', '')


def test_the_script_reads_no_token_from_the_command_line():
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), 'check', '--help'],
        capture_output=True, text=True, timeout=60, check=False,
        env={**os.environ, 'PYTHONPATH': str(ROOT)},
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    assert '--token-file' in proc.stdout
    assert '--token ' not in proc.stdout
