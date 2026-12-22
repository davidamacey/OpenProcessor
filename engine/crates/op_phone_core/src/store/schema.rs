//! The tables of the phone's store and the version they carry.
//!
//! The version is SQLite's `user_version` pragma
//! (<https://www.sqlite.org/pragma.html#pragma_user_version>), a 32-bit number in the database
//! header that the application owns. A change of the tables is a new entry of [`MIGRATIONS`];
//! the store never edits an entry that has shipped.

/// The version the tables below end at.
pub const CURRENT_VERSION: u32 = 12;

/// One script per version; entry `n` takes a database from version `n` to `n + 1`.
pub const MIGRATIONS: &[&str] = &[
    V1,
    V2,
    V3,
    V4,
    V5,
    REBUILD_ASSETS,
    V7,
    V8,
    V9,
    V10,
    V11,
    V12,
];

/// Tables the feed fills; a `sync.reset.v1` empties them and the checkpoints. The hint queue is not
/// among them: it holds what the phone read, not what the server sent.
pub const SYNCED_TABLES: &[&str] = &[
    "album_members",
    "albums",
    "shared_album_members",
    "shared_albums",
    "photos",
    "checkpoints",
];

const V1: &str = "
-- What the feed sent (one row per photo, album and membership the person may see).
CREATE TABLE photos (
    image_id    TEXT PRIMARY KEY,
    aspect      REAL NOT NULL,
    thumbhash   TEXT,
    taken_local TEXT,
    taken_utc   TEXT,
    favourite   INTEGER NOT NULL CHECK (favourite IN (0, 1)),
    in_timeline INTEGER NOT NULL CHECK (in_timeline IN (0, 1)),
    media       TEXT NOT NULL CHECK (media IN ('photo', 'video', 'live')),
    duration_s  REAL,
    stack_id    TEXT,
    stack_pick  TEXT,
    badges      TEXT NOT NULL,
    alt         TEXT NOT NULL,
    updated     TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE albums (
    album_id       TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    cover_image_id TEXT,
    count          INTEGER NOT NULL,
    sort           TEXT NOT NULL,
    updated        TEXT NOT NULL
) WITHOUT ROWID;

CREATE TABLE album_members (
    album_id  TEXT NOT NULL,
    image_id  TEXT NOT NULL,
    position  REAL NOT NULL,
    PRIMARY KEY (album_id, image_id)
) WITHOUT ROWID;
-- A photo's delete line removes its memberships by image id.
CREATE INDEX album_members_by_photo ON album_members (image_id);

-- The last ack stored per feed kind (the text the server wrote).
CREATE TABLE checkpoints (
    kind TEXT PRIMARY KEY,
    ack  TEXT NOT NULL
) WITHOUT ROWID;

-- What the shell exported and the core hashed: a resource is read once, then known by
-- (local_ref, resource_kind, modified_ms, size).
CREATE TABLE local_assets (
    local_ref     TEXT NOT NULL,
    resource_kind TEXT NOT NULL CHECK (resource_kind IN (
        'photo', 'video', 'paired_video', 'full_size_photo', 'full_size_video',
        'adjustment_data', 'alternate_photo')),
    modified_ms   INTEGER NOT NULL,
    size          INTEGER NOT NULL,
    created_ms    INTEGER NOT NULL,
    image_id      TEXT,
    imohash       TEXT,
    sha256        TEXT,
    state         TEXT NOT NULL CHECK (state IN (
        'new', 'hashed', 'present', 'absent', 'uploaded', 'verified', 'server_deleted')),
    last_error    TEXT,
    PRIMARY KEY (local_ref, resource_kind)
) WITHOUT ROWID;
CREATE INDEX local_assets_by_state ON local_assets (state, created_ms);
CREATE INDEX local_assets_by_image ON local_assets (image_id);

-- One upload per resource: its place in the queue and the back-off of its retries.
CREATE TABLE uploads (
    local_ref       TEXT NOT NULL,
    resource_kind   TEXT NOT NULL,
    state           TEXT NOT NULL CHECK (state IN ('queued', 'in_flight', 'done')),
    attempts        INTEGER NOT NULL DEFAULT 0,
    next_attempt_at INTEGER NOT NULL DEFAULT 0,
    last_error      TEXT,
    PRIMARY KEY (local_ref, resource_kind),
    FOREIGN KEY (local_ref, resource_kind)
        REFERENCES local_assets (local_ref, resource_kind) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE INDEX uploads_due ON uploads (state, next_attempt_at);
";

// Chapter 17. `photo.v2` rows carry `hdr_kind`: a store of `photo.v1` rows is emptied here and filled
// again by the next sync (the server answers a `photo.v1` checkpoint with a reset anyway), so no
// row is converted.
const V2: &str = "
DELETE FROM album_members;
DELETE FROM albums;
DELETE FROM photos;
DELETE FROM checkpoints;
ALTER TABLE photos ADD COLUMN hdr_kind TEXT CHECK (hdr_kind IN ('none', 'gain_map', 'pq', 'hlg'));
";

// The readings the phone made of its photos and has not sent yet (chapter 17).
const V3: &str = "
-- One row per reading waiting to be sent, in the order the shell handed them in. A newer reading of
-- the same photo, kind and model replaces the waiting one (and goes to the back of the queue).
-- AUTOINCREMENT because a number must never come back: a send removes its rows by number
-- (https://www.sqlite.org/autoinc.html).
CREATE TABLE hint_queue (
    seq        INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id   TEXT NOT NULL,
    kind       TEXT NOT NULL CHECK (kind IN ('text', 'labels', 'quality', 'aesthetics')),
    model      TEXT NOT NULL,
    payload    TEXT NOT NULL,
    created_ms INTEGER NOT NULL,
    UNIQUE (image_id, kind, model)
);
";

// Browse reads (chapter 16, PC16d): the sort keys as virtual generated columns
// (https://www.sqlite.org/gencol.html: a VIRTUAL column can be added by ALTER TABLE and indexed), and
// one index per read, each named for the query that needs it (`store/browse.rs`). Nothing is
// rewritten: a virtual column holds no data, and the indexes fill from the rows already there.
const V4: &str = "
ALTER TABLE photos ADD COLUMN taken_sort TEXT GENERATED ALWAYS AS (ifnull(taken_local, '')) VIRTUAL;
ALTER TABLE photos ADD COLUMN taken_month TEXT
    GENERATED ALWAYS AS (substr(ifnull(taken_local, ''), 1, 7)) VIRTUAL;
-- months and timeline_page
CREATE INDEX photos_timeline ON photos (in_timeline, taken_month, taken_sort DESC, image_id DESC);
-- favourites_page
CREATE INDEX photos_favourite ON photos (taken_sort DESC, image_id DESC)
    WHERE favourite = 1 AND in_timeline = 1;
-- albums_page
CREATE INDEX albums_by_name ON albums (name COLLATE NOCASE, album_id);
-- album_page in the album's own order
CREATE INDEX album_members_by_position ON album_members (album_id, position, image_id);
";

// The months list is the first thing a phone shows. SQLite marks every column before a virtual
// generated column as used, so the `taken_month` column cannot make `months` a covering scan of a
// table this wide; an expression index can. `taken_local` ends the key because the grouped
// expression reads it: with it the scan is covering and needs no sort. The expression is the one
// of `taken_month`, written out, and `MONTHS_SQL` spells it the same way.
const V5: &str = "
CREATE INDEX photos_months ON photos
    (in_timeline, substr(ifnull(taken_local, ''), 1, 7), taken_local);
";

// Part B of the phone's backup (chapter 16, PC16d). `local_assets` is rebuilt (SQLite's 12-step
// procedure, run with foreign keys off by `migrate.rs`, so the drop cannot cascade into `uploads`):
// `size` becomes nullable because PhotoKit gives no size before iOS 27, and the table gains the
// phone-deleted mark, the export back-off and the last failure code. Every row is copied; no hash is
// lost and nothing is read again.
const REBUILD_ASSETS: &str = "
CREATE TABLE local_assets_rebuilt (
    local_ref        TEXT NOT NULL,
    resource_kind    TEXT NOT NULL CHECK (resource_kind IN (
        'photo', 'video', 'paired_video', 'full_size_photo', 'full_size_video',
        'adjustment_data', 'alternate_photo')),
    modified_ms      INTEGER NOT NULL,
    size             INTEGER,
    created_ms       INTEGER NOT NULL,
    image_id         TEXT,
    imohash          TEXT,
    sha256           TEXT,
    state            TEXT NOT NULL CHECK (state IN (
        'new', 'hashed', 'present', 'absent', 'uploaded', 'verified', 'server_deleted')),
    last_error       TEXT,
    local_deleted_ms INTEGER,
    export_attempts  INTEGER NOT NULL DEFAULT 0,
    export_due_at    INTEGER NOT NULL DEFAULT 0,
    last_code        TEXT,
    PRIMARY KEY (local_ref, resource_kind)
) WITHOUT ROWID;
INSERT INTO local_assets_rebuilt (local_ref, resource_kind, modified_ms, size, created_ms, image_id,
                             imohash, sha256, state, last_error)
    SELECT local_ref, resource_kind, modified_ms, size, created_ms, image_id, imohash, sha256,
           state, last_error
    FROM local_assets;
DROP TABLE local_assets;
ALTER TABLE local_assets_rebuilt RENAME TO local_assets;
CREATE INDEX local_assets_by_state ON local_assets (state, created_ms);
CREATE INDEX local_assets_by_image ON local_assets (image_id);
-- deleted_on_phone
CREATE INDEX local_assets_deleted ON local_assets (local_deleted_ms, local_ref)
    WHERE local_deleted_ms IS NOT NULL;
-- failures, export stage
CREATE INDEX local_assets_export_failed ON local_assets (local_ref, resource_kind)
    WHERE export_attempts > 0;
ALTER TABLE uploads ADD COLUMN last_code TEXT;
-- failures, upload stage
CREATE INDEX uploads_failed ON uploads (local_ref, resource_kind) WHERE attempts > 0;
";

// A photo's `content_etag` (changed-file plan, phone). Existing rows keep every value and read null;
// the first sync that carries an etag sets it, and only a later change of a stored etag drops files.
const V7: &str = "
ALTER TABLE photos ADD COLUMN content_etag TEXT;
";

// The albums other people share with the person (chapter 17, `store/shared.rs`). Read-only copies of
// the feed's `shared_album.v1` and `shared_album_member.v1` rows, keyed by the share because one
// album id belongs to one library but a person may read shares of several. A member holds only what
// the share's details choice lets out (a withheld field is null). One index per read, each named
// for the query that needs it.
const V8: &str = "
CREATE TABLE shared_albums (
    share_id       TEXT NOT NULL,
    album_id       TEXT NOT NULL,
    name           TEXT NOT NULL,
    cover_image_id TEXT,
    count          INTEGER NOT NULL,
    sort           TEXT NOT NULL,
    shared_by      TEXT,
    details        TEXT NOT NULL CHECK (details IN ('keep', 'coarse', 'drop', 'strip')),
    allow_download INTEGER NOT NULL CHECK (allow_download IN (0, 1)),
    updated        TEXT NOT NULL,
    PRIMARY KEY (share_id, album_id)
) WITHOUT ROWID;
-- shared_albums_page
CREATE INDEX shared_albums_by_name ON shared_albums (name COLLATE NOCASE, share_id, album_id);

CREATE TABLE shared_album_members (
    share_id   TEXT NOT NULL,
    album_id   TEXT NOT NULL,
    image_id   TEXT NOT NULL,
    position   REAL NOT NULL,
    aspect     REAL NOT NULL,
    thumbhash  TEXT,
    taken_local TEXT,
    taken_utc  TEXT,
    place      TEXT,
    file_name  TEXT,
    alt        TEXT NOT NULL,
    taken_sort TEXT GENERATED ALWAYS AS (ifnull(taken_local, '')) VIRTUAL,
    PRIMARY KEY (share_id, album_id, image_id)
) WITHOUT ROWID;
-- shared_album_page in the album's own order, and by capture time
CREATE INDEX shared_members_by_position
    ON shared_album_members (share_id, album_id, position, image_id);
CREATE INDEX shared_members_by_taken
    ON shared_album_members (share_id, album_id, taken_sort, image_id);
-- which cached files a withdrawal leaves unreferenced
CREATE INDEX shared_members_by_photo ON shared_album_members (image_id);
";

// The on-device reader reads each backed-up photo once (chapter 17, `store/hint_assets.rs`):
// `hinted_ms` is the time its readings were recorded. The partial index holds only the rows the
// reader's list returns, in its order, so the list costs the rows of a page and shrinks as photos
// are read.
const V9: &str = "
ALTER TABLE local_assets ADD COLUMN hinted_ms INTEGER;
-- uploaded_assets
CREATE INDEX local_assets_unhinted ON local_assets (created_ms, local_ref)
    WHERE resource_kind = 'photo' AND hinted_ms IS NULL AND local_deleted_ms IS NULL
      AND image_id IS NOT NULL AND state IN ('present', 'uploaded', 'verified');
";

// The name PhotoKit gives a resource (`PHAssetResource.originalFilename`, e.g. `IMG_1234.HEIC`): the
// upload sends it as `OP-Name`, so the library can serve the file under the name it had on the phone.
const V10: &str = "
ALTER TABLE local_assets ADD COLUMN original_name TEXT;
";

// The assets the app is removing from the phone itself to free space, written before the system is asked.
// The app can be killed between the system's deletion and the core hearing of it; the next look at the
// library then finds them gone and must not take them for photos the person deleted.
const V11: &str = "
CREATE TABLE freeing (
    local_ref TEXT PRIMARY KEY
) WITHOUT ROWID;
";

// Before the late-answer fix, the answer to an upload could land on the row of an edit made while the file
// was sent: the row then says the server holds a photo whose hash the core never computed, the listing
// finds it unchanged and nothing verifies it, so the edit was never sent. Every such row is read and sent
// again; the server answers `duplicate` to a file it has. A photo deleted from the phone cannot be read:
// its row waits, and `sync` resets it if the photo comes back.
const V12: &str = "
DELETE FROM uploads WHERE (local_ref, resource_kind) IN
    (SELECT local_ref, resource_kind FROM local_assets
     WHERE sha256 IS NULL AND local_deleted_ms IS NULL
       AND state IN ('hashed', 'absent', 'present', 'uploaded', 'verified'));
UPDATE local_assets
    SET state = 'new', image_id = NULL, imohash = NULL, last_error = NULL, last_code = NULL,
        export_attempts = 0, export_due_at = 0, hinted_ms = NULL
    WHERE sha256 IS NULL AND local_deleted_ms IS NULL
      AND state IN ('hashed', 'absent', 'present', 'uploaded', 'verified');
";
