"""The Backup screens hold no state, refusal or level word of the server: those come served.
Reads the source of `frontend/src/lib/components/backup` (the tests excluded)."""

from __future__ import annotations

import re
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[3] / 'src' / 'lib' / 'components' / 'backup'
# The target states and error codes of `src/schemas/curation/backup.py`.
WORDS = (
    'never_run',
    'overdue',
    'failing',
    'target_missing',
    'target_full',
    'wrong_password',
    'not_verified',
    'repository_locked',
    'dump_failed',
    'source_unreadable',
    'verify_mismatch',
    'not_enough_space',
    'pooler_in_path',
    'schema_too_new',
    'backup_queue_paused',
    'restore_running',
    'kept_database_exists',
    'jobs_still_running',
)


def test_no_target_state_or_refusal_word_is_in_the_source():
    files = [
        f for f in SOURCE.iterdir() if f.suffix in {'.svelte', '.ts'} and '.test.' not in f.name
    ]
    assert files, 'the source folder moved'
    pattern = re.compile('|'.join(WORDS))
    found = {f.name: sorted(set(pattern.findall(f.read_text()))) for f in files}
    assert {name: words for name, words in found.items() if words} == {}
