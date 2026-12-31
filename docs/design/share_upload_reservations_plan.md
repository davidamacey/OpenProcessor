# Upload places of a share link are free again after a crash

Status: 0.8.0. Fault: `commit` (`src/services/sharing/uploads.py`) counts an upload on the link (`share_links.uploaded_files`,
`uploaded_bytes`) before the photos are stored, and only `_refund` or `_record` gives back what was not used. A server that is killed
in between leaves the count, and the link says "full" too early for good.

## Design: count at the end, hold a place meanwhile

`uploaded_files` and `uploaded_bytes` hold finished uploads only. An upload in progress holds its place with a row of
`share_upload_reservations`, which counts while it is younger than `RESERVATION_MAX_S` (7200). Nothing is ever subtracted from the link.

* `reserve`, one transaction: `SELECT ... FOR NO KEY UPDATE` of the link's row (takes uploads, not revoked, its limits); then, as a
  statement of its own, the sum of its live reservations (`created_at > now() - 2 h`, the database's clock); finished + live + new
  within both limits: insert the reservation and return its key; else refuse. In READ COMMITTED a statement sees what was committed
  before it began, so the second of two uploads sees the first one's row
  (<https://www.postgresql.org/docs/18/transaction-iso.html#XACT-READ-COMMITTED>).
* `settle(key, stored_files, stored_bytes)`, a transaction of its own straight after the ingest and before `_record`: add what was
  stored to the link, delete the reservation. A failed ingest: only the delete. `_record` no longer touches the link's row: it
  inserts contributions, which take a key share lock on `album_shares`, while `delete_share` holds that row and waits for the link's
  row by its cascade; together they are a deadlock (<https://www.postgresql.org/docs/18/explicit-locking.html#LOCKING-DEADLOCKS>).
  Its 404 for an album that is gone also no longer rolls the count back.
* What a link may still take (`counters`, and `link_access.py` through it): finished plus live, in one statement. The owner's pages
  and the backup show and keep finished uploads and stay as they are.
* `share_sweep` (hourly, exists): deletes stale reservations in batches (`FOR UPDATE SKIP LOCKED`). Correctness does not need it.

## Table (revision `0115_share_upload_reservations`, additive)

`share_upload_reservations`: `reservation_key` bigint identity primary key; `project_id` (row-level security and foreign key as
`share_contributions`); `link_key` bigint not null references `share_links` on delete cascade; `files` integer > 0; `bytes` bigint >= 0;
`created_at` timestamptz default `now()`. Indexes `(link_key, created_at)`, `(project_id)`, `(created_at)`. The downgrade drops it. The dump of a backup
holds open rows; after a restore they are stale and count nothing.

## Limits of the guarantee

* The places are taken after the body has landed, so a slow upload holds none. Only the ingest runs under a reservation: with the
  default bounds (128 photos, 16 at once, 120 s of engine budget a photo) at most about 16 minutes. A configuration that lets one
  request run longer than two hours can pass the limit by that one upload; the count is still true afterwards. No time limit is put
  on the ingest: it commits in groups, and a cancel between them would leave photos that belong to no sender.
* A kill after a group of photos was stored and before `settle` leaves these photos uncounted and out of the album.
* Counts lost before 0.8.0 cannot be told from real uploads; the owner raises the link's limit.

## Tests (each fails first)

1. A killed upload (a reservation, then nothing): `target` and `commit` accept again after two hours, not before; the sweep deletes
   the row; a running reservation is never deleted.
2. Two commits at once on a link with one place left: exactly one passes, repeated many times; also with a stale row present.
3. Refused photos, a failed ingest and a duplicate count as before the change.
4. `delete_share` against `settle` and `_record` at the same time: no deadlock. An album that is gone: the stored photos are counted.
5. Link, share or library deleted with an open reservation: the row goes. Another project sees none.
6. A restore from a dump with an open reservation never lets the link pass its limit.
7. Migration: fresh database, upgrade from the 0.7.0 schema, round trip, one head, models and schema agree; plan tests for each new
   statement.
