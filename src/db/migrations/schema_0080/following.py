"""The tables of "is a vehicle following me" (plan 15 section 4.8).

No plate text is stored in an alert: the text shown is read from the members' readings when the alert is served, so
purge, retention and erasure of readings take it away. A track belongs to one alert (``uq_following_alert_sightings_
track``); an alert with no member left is deleted by the repository. A known vehicle (the family's own car) never
alerts and is matched by look-alike key.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import (
    IDENTITY,
    PROJECT,
    Constraint,
    Table,
    ck,
    closed_set,
    pk,
    uq,
)


IDENTITY_KINDS: Final = ('text', 'look')
ALERT_STATES: Final = ('open', 'dismissed')

FOLLOWING_ALERTS: Final = Table(
    'following_alerts',
    (
        f'alert_key bigint {IDENTITY}',
        'alert_id uuid NOT NULL DEFAULT uuidv7()',
        PROJECT,
        'identity_kind text NOT NULL',
        'cover_still_box_key bigint NULL -> video_still_boxes(still_box_key) SET NULL',
        'first_utc timestamptz NOT NULL',
        'last_utc timestamptz NOT NULL',
        'span_s real NOT NULL',
        'path_m real NOT NULL',
        'n_sightings integer NOT NULL',
        'n_episodes integer NOT NULL',
        'n_places integer NOT NULL',
        'n_turns integer NOT NULL',
        'rule_digest text NOT NULL',
        "state text NOT NULL DEFAULT 'open'",
        'reviewed_at timestamptz NULL',
        'reviewed_by_user_key bigint NULL -> users(user_key)',
        'detected_at timestamptz NOT NULL DEFAULT now()',
        'updated_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('alert_key'),
        uq('uq_following_alerts_alert_id', 'alert_id'),
        ck('identity_kind', closed_set('identity_kind', IDENTITY_KINDS)),
        ck('state', closed_set('state', ALERT_STATES)),
        ck('span', 'last_utc >= first_utc AND span_s >= 0 AND path_m >= 0'),
        ck('counts', 'n_sightings >= 0 AND n_episodes >= 0 AND n_places >= 0 AND n_turns >= 0'),
    ),
)
FOLLOWING_ALERT_SIGHTINGS: Final = Table(
    'following_alert_sightings',
    (
        'alert_key bigint NOT NULL -> following_alerts(alert_key) CASCADE',
        'photo_key bigint NOT NULL',
        'track_no integer NOT NULL',
        PROJECT,
    ),
    (
        pk('alert_key', 'photo_key', 'track_no'),
        uq('uq_following_alert_sightings_track', 'project_id', 'photo_key', 'track_no'),
        Constraint(
            'fk',
            'photo_key_video_object_tracks',
            '(photo_key, track_no) REFERENCES video_object_tracks (photo_key, track_no) ON DELETE CASCADE',
        ),
    ),
)
FOLLOWING_KNOWN: Final = Table(
    'following_known',
    (
        PROJECT,
        'text_fold text NOT NULL',
        'added_at timestamptz NOT NULL DEFAULT now()',
        'added_by_user_key bigint NULL DEFAULT op_scope_user() -> users(user_key)',
    ),
    (pk('project_id', 'text_fold'),),
)
TABLES: Final = (FOLLOWING_ALERTS, FOLLOWING_ALERT_SIGHTINGS, FOLLOWING_KNOWN)

INDEXES: Final = (
    (
        'CREATE INDEX IF NOT EXISTS ix_following_alerts_recent ON following_alerts '
        '(project_id, last_utc DESC, alert_key DESC)'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_following_alerts_open ON following_alerts '
        "(project_id, last_utc DESC, alert_key DESC) WHERE state = 'open'"
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_following_alerts_text ON following_alerts (project_id, updated_at) '
        "WHERE identity_kind = 'text'"
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_following_alerts_cover_still_box_key ON following_alerts '
        '(cover_still_box_key) WHERE cover_still_box_key IS NOT NULL'
    ),
    # the cascade of a re-analysed or erased video's track: no key of the table leads with the photo
    (
        'CREATE INDEX IF NOT EXISTS ix_following_alert_sightings_track ON following_alert_sightings '
        '(photo_key, track_no)'
    ),
)
