# Security Policy

## Sign-in is required, but do not expose this service to the internet

**OpenProcessor's API (port 4603 by default) asks who is calling on every
route except the public ones.** The public routes are the probes (`/live`,
`/ready`, `/metrics`), the API docs assets, the root route and the
sign-in routes themselves. Everything else answers 401 `not_signed_in` without a
credential: a session cookie from signing in with an account, or an API key
(`Authorization: Bearer op_<prefix>_<secret>`) that a person makes for
themselves and limits to scopes. A route nobody classified is closed, not open.
Administrator routes need an administrator.

Sign-in is not hardening for the open internet. The service is designed to run
on a trusted machine or private network. For anything wider, put your own
reverse proxy with authentication and TLS in front of it, and never map its
ports to a public interface.

Several routes are dangerous in the wrong hands, so keep accounts and keys to
people you trust:

- `DELETE /query/image/{id}` — deletes indexed data with no confirmation.
- `DELETE /curation/projects/{project}/models/{model_name}` — unloads and
  removes a promoted model from the frame engine.
- `DELETE /curation/projects/{project}` — deletes a project's rows and
  directories. A real delete needs only `?confirm=<slug>`.
- `POST /ingest/directory` — performs an arbitrary server-side
  filesystem path read; any signed-in caller with access can make the
  server read any path it has filesystem access to.
- `POST /curation/projects/{project}/ingest/batch` and
  `POST /curation/projects/{project}/datasets/preview` — read server-side paths
  too, limited to the configured source roots (`OP_SOURCE_ROOT_HOST`
  mount and the upload root).

The `curation` subsystem (see [`docs/CURATION.md`](docs/CURATION.md), opt-in
behind the `curation` compose profile) adds about 310 operations, about 165 of
them writes, all behind the same sign-in. Projects isolate data
from each other inside the application (row-level security in PostgreSQL refuses
cross-project reads and writes), and a person who is not a member of a project gets
the answer of a project that does not exist (404 `project_not_found`). Members
can reach everything in their project.

Within that boundary, image bytes are authorized per object (OWASP API1:2023,
[broken object level authorization](https://owasp.org/API-Security/editions/2023/en/0xa1-broken-object-level-authorization/)).
`GET /curation/projects/{project}/images/{image_id}/file` and `/thumbnail` serve pixels
by image id, and only when that project's own record holds the photo; any other id
answers the same 404 as an unknown one, and no route takes a file path, so one project
cannot read, or probe for, what another ingested. What stays deployment-level is the list of
mounted source roots and the folder walk an ingest source or bulk preview does to
choose what to ingest: they report the names and files the operator mounted and never
return file bytes.

**If you deploy this service, put it behind a reverse proxy that
enforces authentication, and do not map its ports directly to a public
interface.**

### LAN access from the one-line installer

**Cropwright is reachable on your LAN by default, for homelab or
small-business use. The API itself stays bound to 127.0.0.1. On a LAN bind,
people sign in to Cropwright with their own accounts (an administrator adds them; see
below). Pass `--local-only` to opt out and keep
everything on 127.0.0.1.**

`setup-openprocessor.sh` targets one computer **and** its local network
(homelab, small office). With the `cropwright` tier, the Cropwright web UI
is published on all interfaces (`OP_CROPWRIGHT_BIND_ADDRESS=0.0.0.0`) so other
computers on the LAN can open it; its nginx proxies to the API over the
Docker network. Every backend port (API, frame engine metrics, ...) stays
bound to `127.0.0.1` unless you pass `--bind` and confirm it. A specific
`--bind` address (say `10.0.0.5`) also narrows Cropwright to that one
interface; `--local-only` always keeps it on `127.0.0.1`.

#### Signing in to Cropwright

Cropwright and the API ask who is calling on every route except the few public ones (the probes and the
sign-in itself): people sign in with their own accounts, and an administrator adds people and gives each a
one-time setup link. The shared basic-auth login of earlier releases is gone:
the command that set that login no longer exists and the installer no longer creates
`secrets/cropwright/`.

- A password and a session cookie sent over plain HTTP cross the LAN in clear text. Mount
  `fullchain.pem` and `privkey.pem` at `secrets/tls` so the Cropwright port speaks https, or put a
  TLS-terminating reverse proxy in front, for anything beyond a trusted network.
- The monitoring UIs keep no login of their own; they stay on loopback unless you publish them.
  Never port-forward any OpenProcessor port to the public internet; put a reverse proxy with
  authentication in front for anything wider.

### Release checksums are integrity, not authenticity

The installer checks every downloaded file against the release's
`SHA256SUMS`, pins images (Cropwright's included) by digest from `images.lock`, and cross-checks each `images.lock` entry's
image repo against `scripts/lib/image_keys.sh`. These catch truncated or
corrupted downloads and an internally inconsistent release. They do **not**
prove who published the release: `SHA256SUMS` comes from the same origin as
the files it covers. Release signing is follow-up work.

### Other default-open components in the shipped `docker-compose.yml`

- **Grafana** has the user `admin`; its password is the file
  `secrets/grafana/admin_password` (never an environment value), a random value
  the installer writes on a new install. A checkout that starts the `monitoring` profile
  gets the same file from `make up`. Change it before exposing Grafana to
  anyone but yourself. In gateway mode (`OP_GATEWAY_SUBPATHS=true`) Grafana
  refuses to start with the default or an empty password. Grafana itself reads
  the file only when it creates its database, so on every start the wrapper sets
  the file's password on an existing `grafana_data` volume with
  `grafana cli admin reset-admin-password --password-from-stdin`: the file is the
  admin password, and a password changed in Grafana's own screen is replaced at
  the next start (change it in the file instead).
- **Prometheus and MLflow** have no login of their own. In gateway mode
  (see [the monitoring guide](docs-site/docs/operations/monitoring.mdx)) the
  gateway sub-paths need an administrator's sign-in, and that person can read
  Prometheus and read and write MLflow experiments and registered models. The
  gateway moves these from "one port each" to "behind the one gateway port".
  Outside gateway mode they have no login. Publish the gateway only on a trusted network or behind an
  authenticating reverse proxy. Gateway mode also refuses to start the four UIs
  when they are published beyond loopback.
- **Saved clustering state.** The saved FAISS index and its metadata (JSON) are plain
  data. The stored UMAP reducer is a Python serialized object, so treat write access to
  the database and to the saved-state directory as trusted.

### VLM endpoints and server-side requests

Any signed-in caller who may configure endpoints can register a VLM endpoint URL and
make the API send requests to it (a test call, a probe, and every labeling
call once it is activated). Endpoint URLs are therefore checked before use:
this stack's own services, link-local and cloud-metadata addresses, and
anything that resolves to them are refused for every spelling of the
address, redirects are never followed, keys are only ever
references to files on the host, and an endpoint outside this deployment
needs an explicit acknowledgement (`OP_VLM_EXTERNAL_POLICY=deny` refuses
them).

The residual risk is deliberate: a URL that resolves to another host on
your private network (a router, a NAS, an internal admin page) is a valid
VLM endpoint as far as the API can tell, so a caller who can reach the API
can make it send synthetic probe requests and OpenAI-shaped chat requests
there. DNS is checked when an endpoint is saved, tested, activated and
built, and again by every labeler before it sends, at most every 30 seconds
(a refusal is immediate and stays until the host is acceptable again). The
connection is pinned to what was checked: the check resolves the host once,
and the HTTP client connects only to those addresses (the `Host` header and,
for https, the TLS server name and certificate check stay the endpoint's
name), so a name that is rebound after the check cannot redirect a request.
A re-check that passes re-pins to its own fresh answer, which is how an
endpoint whose container restarted at a new address keeps working. A literal
IP has nothing to re-resolve and is not pinned. A pinned client does not use
proxy environment variables, since a proxy would resolve the name itself. The probe of an endpoint outside the
deployment is only made once the endpoint carries `allow_external`, because the probe sends its key. A
credential written into `OP_VLM_URL` is dropped, never served or logged.
Put the API behind your own network controls, as the rest of this document
already says.

None of this is a bug to be reported; it is the current, deliberate state of the project.
Accounts and sign-in keep one household's people apart from each other, but this is still
a tool for a trusted machine or private network, not for the open internet; the limits are
listed under [What accounts do and do not protect](#what-accounts-do-and-do-not-protect).

## What accounts do and do not protect

Every person has an account, an administrator can add and disable people, and the install owner is the
first account (the installer prints its one-time setup link; `./openprocessor user setup-link` makes another).
The threat model is a household or small team on a private network: people who may be curious about each
other's photos, a visitor's phone on the LAN, a lost or shared device. It is not a hostile network.
Written plainly, so nobody is surprised:

- **An administrator can reset a person's credentials.** An administrator makes a person's setup link, which
  signs the person in once they set a password. The install owner's link comes only from the server's terminal.
- **Anyone with shell access to the server can read every file.** The database, the photos, the key files
  under `secrets/` and the backups are ordinary files. Accounts do not protect against the person who runs the
  machine.
- **The locked folder is an access gate, not encryption.** Its PIN decides who the server shows the photos to;
  nothing on disk is encrypted with it.
- **Plain `http://<lan>:4603` carries keys in clear.** A password, a session cookie or an API key sent over
  plain HTTP can be read by anyone on the path. Use the HTTPS address (`secrets/tls`, or your reverse proxy).
  The `https_required` guard refuses only the routes that take a secret; it cannot encrypt anything else.
- **`/ready` shows the state of the server's dependencies to anyone who can reach the port.** The probes
  `/live`, `/ready` and `/metrics` are public by design.
- **The compose network's internal calls are plain HTTP** between containers on the same host.
- **The gateway sub-paths** (Grafana, Prometheus, MLflow behind Cropwright) need an administrator's sign-in,
  and that person can read and change what those tools hold.
- **The built-in library and the inference routes that store results belong to the install owner.** Other
  people get their own libraries.
- **Passwords** can be the only way in (owner choice); passkeys and single sign-on are offered, and an
  administrator can require a passkey for a person. A 72-hour setup link and 14-day idle / 90-day absolute
  session lifetimes are recorded exceptions.

The level the design aims at is OWASP ASVS 5.0 level 2. Every requirement, whether it is met, and each
exception with its reason is in [docs/research/accounts_asvs_l2.md](docs/research/accounts_asvs_l2.md).

## Sharing and remote access

A share link is a capability: **anyone who holds it can open it**, forward it and save the
pictures, from wherever the address it is built from is reachable. A link carries its key in the
part of the address after `#`, which a browser never sends, and a password and an expiry can
be added. To take a link back, revoke or rotate it: a revoked link answers "not found", the same
as one that never existed. Cropwright's nginx sends `Referrer-Policy: no-referrer` and
`X-Robots-Tag: noindex, nofollow, noarchive` with every share page and answer, and `robots.txt`
keeps crawlers off `/s/`; a share answer is never cached by a shared cache.

To open links from outside the home network:

- **Tailscale Serve first.** It publishes Cropwright to your tailnet only, with a real certificate;
  nothing is opened to the internet. Funnel makes it public and is a choice, not a default.
- **Or one outer proxy with automatic public certificates** (for example Caddy) in front of
  Cropwright's HTTPS port, on the server host. Never two proxies, and never the API port.
- **Never forward the API port** (4603) or another backend port, and keep `OP_BIND_ADDRESS` at
  `127.0.0.1`. Set `OP_PUBLIC_URL` to the one address people open; a link is refused while it is
  unset or starts with `http` (a loopback address is allowed for this computer only).
- A proxy you trust is named in `OP_TRUSTED_PROXIES`; only then is its `X-Forwarded-For` believed.
  Cropwright's nginx otherwise gives the API the connection's own address and drops any
  `X-Forwarded-For` a visitor wrote, so the sign-in and link limits cannot be dodged with a
  forged header.

The admin's Remote access page (`GET /curation/server/remote_access`) checks the API port, the
public address and its scheme, https, the mail account and whether links reach beyond the home
network, and says in one sentence what is wrong. The step-by-step guide is
[Remote access and share links](docs-site/docs/deployment/remote-access.mdx).

**Email.** Share emails go from your own mail account (Settings, Server settings, Email) and are
the only mail this server sends. An email holds words, a count and a link to an account page of the share:
no picture, no file name, no place, no person's name but the sender's and no comment text. Its
`List-Unsubscribe` address carries a token in the path that can switch off one kind of email for one
person and nothing else; web server logs keep the path, so treat the token as that small. The mail
password is read from a file (`secrets/smtp/password`), never from the environment or the database. On the
scale layout only the periodic worker mounts it; on the home layout the combined `api` container does (see
[the combined container](#the-combined-container-of-the-home-layout)). Unencrypted mail (security `none`) is refused to a host that is
not on your network. The page of what leaves this host (`GET /curation/projects/{project}/library/outbound`)
lists the mail account when it is set. The provider that sends your mail signs it (DKIM); this server cannot.

Photos that show other people are their personal data. Sharing inside your own household is
outside the GDPR (Recital 18); sharing more widely is not. This is not legal advice.

## Other apps that use the image engine

The frame engine can be used by other apps (see
[Use the engine from another app](docs-site/docs/guides/use-the-engine-from-another-app.mdx)). It is not for the
open internet.

**Who can reach it.**

- Its gRPC port (8001) is never published. Containers on the compose networks `op_net` and `engine_net` reach it.
  Another compose project that joins `<project>_engine_net` reaches the engine and no other service.
- A published port (4620) is off by default. `./openprocessor engine-clients publish` binds it to `127.0.0.1`, or
  to one private address of the computer, which then needs TLS. Public addresses are refused. A port published by
  Docker is not filtered by `ufw` or `firewalld`, so never forward it from your router.
- The metrics port (inside 8002, on this computer 4613) has no sign-in and shows client names and call counts. A
  container on `engine_net` reaches it too.
- The segmenter (SAM 3) has no sign-in on either port, so both must stay inside the compose network: its gRPC port
  is published nowhere and `--tiers engine,segmenter` publishes neither, but a product install publishes its HTTP
  port (4611) on `OP_BIND_ADDRESS`, this computer unless you change it, and every container of the product can
  call it.

**Sign-in.** Every call names a client and sends its secret. Only the liveness call needs none. The answer to
every failed sign-in is the same. The secrets are files under `secrets/engine/`, mode 600 in folders of mode 700,
and the engine refuses a clients file or a secret file that other users of the host can read. A change to a client
is in force within 5 seconds.

**What a stolen client secret opens.** Whoever holds it can send the engine pictures and get answers, up to the
client's queue class and calls in flight, and so use your GPU. If the client has mounts, they can also name files
under them by key and read what the engine finds in them: objects, faces, face vectors and text. No answer
returns a picture. They cannot load or unload a model, run raw model calls or use the video service. Run
`./openprocessor engine-clients rotate NAME` or `remove NAME`.

**The product's own secret** (`secrets/engine/clients/openprocessor`) is an operator's: it can run models
directly, load and unload them, and use the video service, which reads files of the product and returns pictures
from them. Keep it as carefully as the database passwords.

**Plain traffic.** Inside the compose networks the traffic has no TLS, so a container that can read the network's
packets can read a secret. That is accepted for a home lab. Put only containers you trust on `engine_net`.

**Shared decoders.** A picture another app sends is decoded in the same process, by the same decoders, as your own
uploads. A defect in a decoder can stop the engine for every app until it restarts. Where the engine takes video
clips (`OP_FRAME_ENGINE_CLIPS`: on in an install of the engine alone, off beside the product), a clip of another app
reaches the video file readers and the card's video decoder in that process too.

**Clips are not kept.** A clip is written to a scratch file only the engine's user can read, under a random name, and
the file is deleted when the call ends, however it ends. What a killed engine left is deleted at its next start. All
clips together hold at most 2 GiB of the disk, and the clips of one app at most half of that.

**A made-up video file cannot hold the engine.** The readers of MP4, MOV, WebM and Matroska stop after a number of steps
and samples that a real file of that size does not reach, and refuse the file. At most four are read at once.

## Privacy: face data

Face embeddings, person ids and person names are biometric and personal data. They are
stored in the record of the library that ingested them: the `faces` rows, their ArcFace vectors, and the
person ids and names on the person items.

- **Switch the face models off.** `OP_FACES_ENABLED=false` in `.env` (or `--no-faces` at
  install) stops all face detection and embedding: the `/faces`, `/persons` and `/search/face`
  routes answer `400` with `error: faces_disabled`, ingest and
  analyze skip faces and report `faces_enabled: false`, the frame engine does not preload SCRFD and
  ArcFace (the CLI and the Makefile leave them out of `OP_MODEL_PRELOAD`), and `/ready` stops requiring them.
  A malformed value refuses startup.
- **See what is still stored.** Switching off does not delete anything. While face data is
  stored, the API logs `faces_disabled_with_stored_data` at startup and `/ready`
  `services.faces` reports the counts (never ids, names or vectors). `/ready` stays ready.
- **Delete it.** `./openprocessor faces purge --dry-run` prints the counts;
  `./openprocessor faces purge --yes` deletes every stored face (rows, embeddings, person ids and
  names) of every project through the erasure runner (a job per project, so the library workers must
  be running) and writes a counts-only row to the `privacy_purges` table. The purge refuses to run
  while faces are on, so nothing writes new face data meanwhile. It is a command line action only: the API has no
  authentication, so it has no purge route. The whole-body crops of people are not deleted.
- **What the purge does not reach:** database dumps you took yourself, backups of
  `data/`, container or Loki logs written by older versions (a person rename used to log the
  name), and copies a client already downloaded.

## Privacy: plate text

A reading of plate text (a registration plate, a serial number) can identify a person, and it
is also plain data in the person's own photos. A project reads it by default: a region profile with
`plate_text` set marks its regions as such text, and each project then has a mode: `raw` stores the
reading as text, and `off` reads, stores, shows and searches no text. A project gets the lower of its
own mode and the deployment ceiling `OP_PLATE_TEXT_MAX_MODE` (default `raw`; `off` forces `off`
everywhere), and a project with no mode of its own gets `raw` (owner decision, 6 December 2026).
Under a ceiling of `off` the engine also refuses `Plates`, alone and in `Analyze`, to every other app that
calls it; its `Text` method reads any text in a picture and stays on.
The people the project already serves see and search the text; what leaves the owner's hands is a choice:
a share, link, guest answer or share zip carries it only when that share's own "include plate
text" switch (`include_plate_text`) is on, off for a new share, and an export carries it only with
the explicit include option. There is no mode that
hides a stored reading behind a key: a reading is plain text or it is not stored.

- **Where a reading lives in `raw`.** The readings of the region stage (`box_texts`), the folded text
  of each box (`box_state`) and its fragment search copy, the claims that hold a typed reading or the
  text of a box a person drew, and whole-photo text lines and their search document where they lie on
  such a box. Any member of the project can read and search them.
- **Where it never lives.** Logs, job rows, job events, operations, the run records of the region
  text jobs, exports (unless the include option is set), a cloned project (a clone copies the
  settings, mode included, never a reading), a combined project (a combine copies readings only into a
  project whose mode is not `off`) and a photo sent to another project. For logs and job rows this
  holds on three paths: every database engine hides statement parameters, so a failed write does not
  print its values; a failed job keeps the type and SQLSTATE of a database error and nothing else of
  it; a validation error of a claim payload, a box edit or an item filter carries no input; and the
  logging setup of the API, of the Celery workers and of the detection and VLM workers masks a reading
  by name, scrubs the `[parameters: ...]`, `DETAIL:` and `CONTEXT:` fields of a database error (to the
  next field, so a reading with a line break is masked whole) after a traceback is formatted, and the
  access log carries a request path without its query string (a search by text puts the reading
  there). The trainer, evaluator and export images log through their own setup and never read a
  reading. An export made with a filter on text records that a text filter was used, never its value.
  VLM requests carry crop pixels, as before.
- **Turning a library to `off` purges it.** `off` means not stored and not findable. When a library's
  effective mode turns to `off` (a `PUT` of its policy, or the deployment ceiling and a restart) the
  stored readings are removed by the purge job below: the policy request queues it and names it in
  `purge_job_id`; a ceiling change has no request, so a ten-minute check starts it for each library that
  is `off` while its readings or text-search copy still hold one (at most four per tick). Until the job
  ends, a reading may still be found; a share never serves one while the library is `off`. While the mode
  is `off`, a box a worker finds is stored with no text and a typed reading is refused. A workspace is not
  purged on its own (its scope needs an active region profile that marks plate text): there the mode
  only stops new readings, and the command below removes the stored ones. Copy text is not plate text
  and stays in every mode, in a library and in a workspace.
- **Keep for N days.** A reading lives as long as its photo unless the project sets `raw_retention_days`; then a
  daily check (02:50, server time) starts the purge job for each project with the setting and a reading run older
  than it, and the job removes the readings of every item whose readings are all older than that many days.
  With no setting nothing is removed by age.
- **Remove it by hand.** `./openprocessor plate-text purge --project SLUG --dry-run` prints the counts of
  every place that holds a reading (the readings, the box state, the claims, the crop and photo lines,
  the fragment copy `txt` and the search documents `photo_search`); `--yes` removes them for the objects the active region profile
  marks as plate text (its `parent_classes`; every item when it names none, an item counting by its
  current class or proposal or by any class a claim ever gave it): the readings and their search copy,
  the text of the claims of those photos that hold a typed reading or a drawn box's text (withdrawn
  claims and the claims of an item that no longer exists too), the crop text lines and the photo lines
  on a box, and it rebuilds the photos' word-search documents (in a library they hold the text read
  on a photo's boxes; the count `photo_search` is the photos whose document still does). In a library
  the scope is every item. A claim keeps its id and everything but its text, so a box keeps
  its place, state and lock, the item's box does not move and the undo history reads as before. It is a
  job of the library workers, one project at a time. It counts every place before and after and writes
  a counts-only row to the `privacy_purges` table, flagged `failed` when it stops early, and it pauses
  the project's region stage while it runs and resumes it after (a pause you set stays). It refuses
  unless that project's own mode is `off` and, in a workspace, an active region profile marks identity
  text (a library is always marked); a purge of
  one project needs no change to the others or to the deployment ceiling. No re-read or vote runs while
  it does. The API has no purge route: the command line, the policy change of a library and the check start it.
- **What the purge does not reach:** database dumps you took yourself, backups of `data/`, container
  or Loki logs written by older versions, exports, training sets and experiment artifacts made before
  the export manifest dropped its text field (they hold the text per box), the readings a combine
  copied into another project while that project's mode allowed it (purge that project too), and
  copies a client already downloaded. Copy text is whole-photo text: it is stored and
  searchable in every mode, a plate that appears in it included, and the plate-text purge does not remove it
  (`./openprocessor ocr purge` empties the core text index).

## External model endpoints and the research judge

When external use is enabled, an external VLM endpoint (a registered
endpoint with `allow_external`, under `OP_VLM_EXTERNAL_POLICY`) and the hosted
research judge may receive **any region kind** (including face, person and
registration-plate regions) and any contact-sheet image the labeling or
research job builds. Nothing filters a region by kind before it leaves the
host. Keep external use off, or use a local endpoint, for data you may not
send to a third party.

## Stored recognized text

Recognized text (OCR lines, region text, registration plates) is ordinary,
searchable label data. Any signed-in caller with access to the project can read and search
it. Curation projects keep it in their own record rows and project delete removes
it. The core `/search/ocr` index is deployment-wide and outside project
isolation; empty it with `./openprocessor ocr purge --dry-run` (counts)
and `--yes` (delete). It writes a counts-only
row to the `privacy_purges` table. There is no purge route. Parse-failure logs of the labelers record reply
lengths, never reply text.

## Capture metadata and location

From 0.7.0 ingest records capture time and GPS coordinates under the
project's `location_policy`, default `store`. `store_coarse` rounds
coordinates to about 1 km and `drop` stores none; a switch to `drop` clears the
project's stored coordinates. Coordinates live only in the images index, never
on items or labels. Exports keep the GPS embedded in the original files, as
today, unless the project's policy is `drop`, in which case the export copy
strips it. The Map page's basemap is drawn by the browser from `OP_MAP_TILE_URL`
(OpenStreetMap by default), so each tile request tells that server which area is
on screen; a self-hosted tile server keeps locations on your network.

## The product's own files in a bucket

With `--storage bucket` or `--storage local-s3` the product's own files (kept originals, thumbnails, crops,
exports) sit in a private bucket. The API has no login, so it reads them itself and serves them: there are no
presigned read URLs for them, and none for an object in your own source buckets either. With `OP_UPLOAD_DIRECT=true` a direct upload URL lets the holder write one object
under `incoming/` for 15 minutes; nothing else. The bucket keys are files under `secrets/storage_s3/` (mode
600), never in `.env` or on a command line; back them up like the rest of `secrets/`. A plain `http://`
endpoint carries the photos unencrypted, so the installer asks for consent. Keep the bucket private and
unversioned.

## Control plane: PostgreSQL, Valkey and Flower

PostgreSQL and Valkey publish no port and sit on the internal compose network only; both require
a password (files under `secrets/`, mode 600, never environment values). Task messages are JSON
only, never pickle. Whoever can reach the broker can enqueue work for the workers, and whoever
reaches the database holds the projects' data, so these two services must stay internal: do not
map their ports, and do not add a service to their network that you do not trust. Back up
`secrets/` with the same care as the data. Flower (the `monitoring` profile) answers on
`OP_BIND_ADDRESS` with a login from `secrets/flower/`; bind it to loopback unless you need it on
the network. Row-level security in PostgreSQL keeps one project's transaction from reading
another's rows; it protects against a bug in the application, not
against a caller of the API.

### The combined container of the home layout

On the home layout the front, the Python API, the two Celery workers and the beat run as processes of one
container, `api`, under s6-overlay as the non-root `appuser`, with a read-only root, no added capabilities and
`no-new-privileges`. They share one filesystem and one user, so a memory-safety bug in any member (the front
reads untrusted uploads through ExifTool, the workers read image and video files) could read whatever the
container mounts. What the container mounts is therefore limited to the app's own secrets: the database
application and vector passwords, the queue password, the object store keys, and the library, VLM,
OpenTranscribe, mail and (with the curation tier) service-key secrets. Each member can read these; the scale
layout keeps each of them in only the container that needs it.

It does not mount the database owner or superuser passwords, the backup repository secrets and folders, the
database's data folder, the install's `.env` or the compose file. The `backup` queue is not consumed by the
combined container: `backup-worker` stays its own container on both layouts and is the only place those
secrets are mounted. The front never receives the Postgres superuser or backup secrets. The container
has no published port other than the API port, and a one-off `./openprocessor` job runs in a separate
container started with the same restrictions. The scale layout is unchanged: one container per queue and per
secret.

## Calendar connection: the Google token

A connected Google calendar is a refresh token, which lets whoever holds it read that calendar until it
is revoked. It is stored encrypted (Fernet, `cryptography`) in `calendar_accounts.secret_ciphertext`; the
key lives in `secrets/library/token_key` (mode 600 in a mode 700 folder, mounted read-only into the API
and the library worker only, never in the database, an environment value or a log), one Fernet key per
line, newest first. A database backup holds ciphertext only. A restore without the key file, or a secret
no listed key opens, sets the account to `needs_reauth`; nothing is decrypted with a guessed key. The
access token is never stored. The sign-in uses PKCE and a single-use state (ten minutes, in Valkey), asks
only for the two read-only calendar scopes and `openid` (the identity token's signature, audience, issuer and
expiry are checked with `google-auth`; its `sub` names the account), and a state belongs to the project that
started it. No token, code, key or sign-in address is written to a log or echoed in an error, including a 422.
Disconnecting revokes the grant at Google and deletes the secret, except while another stored account of the
deployment holds the same Google person: Google's revoke ends all of that person's grants for the app, so
only the local secret is deleted then. Cropwright's access log writes a request whose query
holds a `code` as its path only, and never the query of a Referer, so the sign-in code is not logged there
either. Treat
`secrets/library/` like `secrets/postgres/`.

## Monitoring profile and the container runtime socket

The opt-in `monitoring` profile mounts the container runtime socket
(`/var/run/docker.sock`) read-only into its collectors. A read-only mount does
not restrict the socket's API: whoever controls such a container can still
issue any runtime request, including starting containers. Enable the profile
only on hosts where that is acceptable.

## Reporting a vulnerability

If you find a security issue that is **not** one of the known gaps
above (for example, a bug that lets an *authenticated, intended* caller
escalate privileges, corrupt data outside their own request, or execute
arbitrary code), please report it privately rather than opening a
public issue:

- Preferred: use [GitHub's private vulnerability reporting](https://github.com/davidamacey/OpenProcessor/security/advisories/new)
  for this repository.
- Alternative: open a GitHub Security Advisory draft, or contact the
  maintainer via the email listed on the maintainer's GitHub profile.

Please include reproduction steps, the affected version/commit, and
your assessment of impact. We aim to acknowledge reports within a few
business days. There is no bug-bounty program at this time.

## Supported versions

This project does not yet maintain parallel supported release branches.
Security fixes land on `main`; use the latest tagged release.
