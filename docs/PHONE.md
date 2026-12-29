# The Cropwright phone apps

The iPhone and Android apps back up a phone's photos and videos to your OpenProcessor library and let you
browse that library on the phone. This page is the user guide and the developer notes in one place. To try a
build on your own phone today, follow [phone_device_testing.md](phone_device_testing.md): it holds the steps for
trusting the install's certificate, building and installing a test build, pairing, what to try and how to report
a problem. This page does not repeat it.

## For people

### Install

- **iPhone.** A TestFlight build, once the owner has uploaded one (see "Releasing" below); until then, a test
  build you make yourself ([phone_device_testing.md](phone_device_testing.md)). TestFlight needs the app
  from the invitation; updates arrive through the TestFlight app.
- **Android.** The Play internal testing track once the owner has uploaded a build; until then, a debug build you
  install yourself ([phone_device_testing.md](phone_device_testing.md)).

### Connect and sign in

Open the library on a computer where you are signed in, then Phones, then "Connect a phone" (a new, empty library offers the same button), and scan the QR code in the app. If your sign-in is older than ten minutes the computer asks you to confirm it is you first.

1. The app shows "Join <library> as <your name>?". Choose Join.
2. The Connect a phone dialog on the computer shows the phone's name and platform. Check the name is your phone and choose Approve (or Deny).
3. The phone connects and keeps only a key that belongs to this phone. It never sees your password.

The code expires after five minutes and works for one phone. "Show a new code" makes another. If the iPhone app may not use the camera, the scanner says so and offers "Open Settings" and "Type the address". If no computer is at hand, or you choose "Sign in instead" in the app, the app opens the server's own sign-in page in the phone's browser and you sign in there. "Forget" on the Phones page, or Sign out in the app, ends the phone's key at once. If the app cannot reach the server, "Sign out anyway" leaves the key in place: remove it on the computer, on your Account page under "API keys". The steps are in [phone_device_testing.md](phone_device_testing.md#pair-the-phone-with-the-library). The design is in [phone_approve_connect_plan.md](design/phone_approve_connect_plan.md).

The phone reaches two ports on the server: the web app's (Cropwright's, 5184 by default) and the upload
service's, `PHONE_UPLOAD_PORT` (4617); `./openprocessor network lan` publishes both on the LAN address.
Allow both through the computer's firewall. With the installer's own certificate authority the QR code
carries the key of the certificate and the app trusts exactly that key: nothing is installed on the phone
([phone_device_testing.md](phone_device_testing.md#trust-the-installs-certificate-authority)). The phone's
browser, which opens only when you sign in on the phone instead of approving it on the computer, warns once about that certificate: continue to the page.

### Back up

The Backup tab backs up photos and videos in the background and on "Back up now". It never stores a photo
twice and carries on after the app was closed or the network dropped. Settings:

| Setting | Meaning |
|---|---|
| Wi-Fi only (on by default) | Back up only on Wi-Fi |
| Allow cellular data (off) | Let backup use mobile data when Wi-Fi only is off |
| Download originals from iCloud (iPhone, on) | Fetch originals that are only in iCloud, so the library holds the original |
| Picture cache | How much space browsing may keep on the phone (1, 2, 5 or 10 GB) |

A video backs up the same way as a photo, up to `OP_PHONE_UPLOAD_MAX_BYTES` (4 GiB by default; the upload resumes
after a break). When the last byte is in, the server checks the file's SHA-256 against the one the phone sent, keeps
the original in its store and answers at once, in a fraction of a second whatever the photo engine is doing: the
upload's answer header `OP-Result` is `accepted` (the file is kept and its processing is queued), `duplicate` when the
library already holds exactly that file, or `member` for a part of a photo (an edit, its recipe, a Live Photo's clip);
`OP-Image-Id` is the id the photo will have. The answer does not say the photo is in the library: a job
(`phone_upload_process`, run by the `phone-ingest-worker` service, one drain at a time per library) then reads the
file, tells a video from a photo by the first bytes (an MP4, QuickTime or 3GP container), ingests a photo through the
photo engine and registers a video the way the library scan does; its analysis runs later on the media worker. The
clip of a Live Photo is a part of its photo, not a video of its own; a part sent while its original is still being
processed waits for it and is recorded the moment the original is stored. Video types other than MP4, QuickTime and 3GP are not accepted by the library.

On iPhone the system decides when background work runs; on Android about every 6 hours at best. "Back up now"
is the sure way. When it would send a hundred photos and videos or more, it asks first and shows how many.

**Pause backup.** The Backup tab and Settings have "Pause backup" ("Resume backup" while paused). Pausing
cancels the uploads under way, keeps everything waiting in the queue and stops "Back up now", the background
passes and the scheduled work until you resume; Resume carries on from where it stopped. The switch survives
closing the app and a restart. The status says "Paused".

**Choosing what to back up.** Ticking albums (iPhone) or folders (Android), or choosing all of them, changes nothing by itself. "Review and start" asks first:
"43 items · about 1.2 GB" with Start backup and Cancel. The size is what PhotoKit gives for each resource (iOS 27 and later), on Android what the media store gives;
an original that is only in iCloud is not guessed, the question says "at least ... size unknown for some", or "size
unknown". Nothing is sent until you tap Start backup, and Cancel keeps the choice that was in force. After that, new
photos in the confirmed choice back up with no question. The newest capture goes first, as in Google Photos and
Immich; a failed file keeps its back-off. The empty state ("Nothing to back up yet") has "Back up now" too. A
Live Photo's clip is sent only after the server accepted its photo, and an iPhone file goes up under its own name
(`IMG_1234.HEIC`, the tus field `OP-Name`, at most 255 bytes of UTF-8; a name with non-ASCII characters is left off the
iPhone's header and the library names the photo from its capture date), which the library shows as the photo's file name.

**While it runs.** The status card says what is going on: "Preparing to back up", "Backing up 3 of 28" (counted over the
background session's transfers, also after the app was left), "Processing on the server", then "Last backup" with its
time. "Waiting for iOS to run backup" appears only when nothing is in flight and iOS has deferred the work. A file the
server refuses counts as failed, shows its served sentence under "Failed" and is tried again after 30 s, then 60 s and
so on, up to an hour. The Photos tab reads the library again when the app comes to the foreground, when a pass ends,
when an upload is accepted and on pull-to-refresh.

**What the server says while it works.** A file goes through four steps, each told the same way to the phone and
the Phones page: uploaded (the bytes are safe on the server), **processing on the server** (a queued or running job
holds them; the verify answer is `processing`), backed up (verify answers `kept`: the photo is in the library and its
file is stored) or **not stored** (the server kept the file and could not make a photo of it; the sentence says why,
and the file is safe there: a photo the server failed on is tried again by itself every day, and the phone shows it as
backed up once it is stored). A photo edited on an Android phone is backed up as a second photo and the
first version stays in the library; an iPhone sends an edit as a part of its photo. The phone deletes nothing on `uploaded` or `processing`, only on
`kept`; while something is processing it asks verify again after `recheck_after_s` (10 s while the uploads move, 60 s
while one is held up, for example by a photo engine that is not running). `OP_PHONE_PROCESSING_MAX_PENDING` (default
2,000, 50 to 100,000) bounds how many accepted uploads one library may hold unfinished: at that many, a new upload is
refused when it is created, before a byte is sent, with `503 processing_backlog` and `Retry-After: 60`, and the phone
sends it again a minute later. A bad database moment at the end of an upload is `503 storage_unavailable` with
`Retry-After: 30`; the file is sent again and nothing is stored twice.

**Status and lists.** The Backup tab always shows, from the phone's own queue and with no server needed, how many
photos and videos are left to back up and how big they are, how many are backed up and how many failed, and the
last backup. A Live Photo or an edited photo counts as one, however many files it has, and it is backed up when the
server has proved every one of them. "Everything is backed up" appears only then; while the server still works on what
it was sent, the tab says "Everything is sent. The server is still processing." When backup is not sending it says why: "Paused", "No network", "Waiting for Wi-Fi", "Cellular data
is off", or "Waiting for iOS to run backup" ("Android" on an Android phone). "Waiting" opens the files left, with
a thumbnail, date and size, a page at a time; on iPhone "Failed" opens the failures, each with its picture, kind,
date, reason and the time it is tried again. A backup pass that fails leaves the counts and lists on screen, under
the reason and "Back up now".

**Large backups and lost networks (iPhone).** While the app is open, a backup bigger than what the phone holds for
upload at once goes on by itself until nothing is left to send. When Wi-Fi returns, or you allow cellular data, a
pass starts by itself. "Last backup" moves only when nothing waits.

**The server no longer accepts the phone (iPhone).** After "Forget" on the Phones page, or when the phone's key was
removed, the Backup tab says so and offers "Connect again", which signs out on the phone; then connect as before.

**Change library.** Settings, "Change library" backs this phone up into another of your libraries without
signing in again: the phone keeps its key. The old library's backup is stopped first, then the old library forgets
this phone, the waiting list for it on the phone is cleared and photos already backed up stay in it; the new library
gets its own backup. You can leave an archived or read-only library too. If the server cannot be reached, or
refuses while the library still lists the phone, nothing changes and the app says why.

### Free up space

Settings, "Free up space after": photos that the library holds, byte for byte (the server verifies the stored
original against the phone's SHA-256), can be removed from the phone once they are older than the number of
days you chose (never, or 7 to 180 days). "Never" turns freeing up off: the screen says so and asks nothing of the
server. Otherwise the Free up space screen shows what would be freed and asks before it
acts. Photos stay in the library. On iPhone the system asks once more and keeps them in Recently Deleted for 30
days.

The server proves every photo again right before it is deleted, up to 500 at a time. A photo you edited since the
backup stays on the phone until the edit is backed up, and the screen says how many stayed. When you leave the app
and come back, the offer is made again from the photos as they are then. Photos the app removed this way never show
under "Deleted on this phone", also when the app is closed halfway.

### Delete sync

Two switches in Settings, both off by default: "Deleting here deletes in the library" (a photo you delete on
the phone is moved to the library's trash, which can be undone) and "Deleting in the library offers deleting here" (a photo trashed in the
library is offered for deletion on the phone). Each act asks first and states how many photos it touches;
nothing is erased from the library by it. Photos deleted on one side wait in the Status screen until you decide.

### Status

The Status screen lists what is backed up, waiting and failed, the last backup, what space was freed so far
and the photos deleted on one side only.

### Hidden faces and plates

The viewer draws what you chose to hide in the library (Privacy, "In the app": blur or hide) over the picture, as the
web app does: the library says which boxes, the phone only draws them. A blur is a blurred copy of the picture in the
box (Android before version 12 draws an opaque fill instead), a hidden box is an opaque fill. While the library has not
settled where the boxes are, or the phone has not been able to ask, the picture is replaced by a placeholder. A video
or a Live Photo's clip is not played while anything of the photo is covered, and Live Text does not read a covered
photo.

The grids (the timeline, the favourites, an album) and the album covers draw the same covers over their thumbnails.
The sync feed carries no boxes, because they would go stale when you change the setting or an analysis finishes, so
the cells on screen are asked for as a batch (`POST /library/phone/photos/redaction`, up to 200 photos). The phone
keeps an answer for a minute while the photo is unchanged, asks again when the photo changes, and takes the
viewer's own read of a photo as the newest answer. A cell with no answer yet, a photo the library says nothing
about (not in your view, not held, or the call failed) and a photo whose analysis has not settled show the
placeholder instead of the picture, and are asked again every few seconds while they are on screen. Albums shared
with you are not covered here: their pictures are made by their owner's library.

### iPhone extras

- **HDR.** A photo or video with HDR shows with its HDR rendering; "Show HDR original" opens the stored file.
- **Live Text.** In the viewer, text in a photo can be selected and copied, read on the phone.
- **Hints.** The phone reads text, labels and codes in a photo and sends them to the library, which keeps them
  only while the server setting Phones, hints is on (Settings, Server settings; on by default; off stores nothing). Faces, plates and text are
  separate: while faces are off for the library the phone's face quality readings are not kept or shown, and the
  faces removal also removes what the phone had already sent. Text the phone read is ordinary text: it is always
  kept and shown, whether or not it lies on a plate, and the text removal (`./openprocessor ocr purge`) removes it.
  A photo's info sheet shows the readings under "Read on your phones".
- **Memory title drafts.** "Suggest memory titles on this iPhone" uses Apple's on-device model (iOS 26 or
  later); the server takes drafts only while the server setting Phones, title drafts is on (Settings, Server settings; on by default) and your library
  uses one only when you choose it.

### The Phones page

In the web app, library, Phones: one row per phone with its state in words (Backed up, Processing on the server,
Waiting, Failing, Not seen), the last backup, the app version, how many of its uploads the server is still processing
(with the sentence that says why they are held up) and how many it could not store (with the latest sentence), and the
last error, and "Forget" to end its key; forgetting also drops the uploads the server could not store.

### Troubleshooting

| What you see | Do |
|---|---|
| The server cannot be reached | Check both ports are open (`./openprocessor network status`). "This server's certificate is not the one this phone was connected to": scan the code on the Phones page again |
| An app of 0.7.0 backs up nothing after the server was upgraded to 0.8.0 | It cannot read the new server's answers. Update the app: the phone stays connected and the next backup sends what is missing |
| Photos wait and never upload | The upload address is the host of `OP_PUBLIC_URL` and port 4617; set `OP_PHONE_UPLOAD_PUBLIC_URL` if the phone reaches the server by another name. `./openprocessor logs phone-upload` |
| A photo or video shows under Failed | Its row names the reason; a file over `OP_PHONE_UPLOAD_MAX_BYTES` (default 4 GiB) is refused when the upload starts (the upload service answers `413` in plain text, `ERR_MAX_SIZE_EXCEEDED`, before the server's own check runs; the app shows it as a refusal, not a retry); a photo above what the image engine reads (`OP_FRAME_ENGINE_MAX_MESSAGE_MIB`, default 256 MiB for one photo file) is refused when it has arrived as "too large for this server to read", with the limit in the sentence; a reverse proxy of your own in front of the upload URL must also allow bodies that large |
| A phone says "Processing on the server" for a long time | The row's sentence says what holds it up. "The server's photo engine is not running": start `frame-engine` (`./openprocessor status`); the photos are safe and are processed when it is back. "Taking longer than usual" or "still starting": the engine runs and the photos follow by themselves. `./openprocessor logs phone-ingest-worker` shows the job |
| A phone's upload is refused with "still processing earlier photos" | `OP_PHONE_PROCESSING_MAX_PENDING` accepted uploads are waiting; the phone sends the file again after a minute, no action needed |
| The phone was forgotten | iPhone: "Connect again" on the Backup tab. Android: Sign out in Settings. Then connect it again |

To report a problem, use the list in [phone_device_testing.md](phone_device_testing.md#report-a-problem).

## For developers

### Layout

```text
engine/crates/op_phone_core/   Rust core: store, sync engine, upload planner, HTTP client (all state and server calls)
engine/crates/op_phone_ffi/    UniFFI bindings (Swift and Kotlin) over the core; nothing else
phone/ios/              SwiftUI app (project.yml for XcodeGen), scripts/, fastlane/
phone/android/          Jetpack Compose app (Gradle), scripts/, fastlane/
```

The shells own screens and the system's background work; the core owns state and every server call. The routes
the phone uses are `.../library/phone/*` in `contracts/openapi/curation.json`; a settings list is in
`env.template` ("Phone upload service", "Phone sync feed").

### Build and test (one recipe per app)

| App | Command | Where |
|---|---|---|
| iOS | `phone/ios/scripts/test.sh` (lint, unit tests, stub-mode UI tests) | a Mac with Xcode 26, XcodeGen, SwiftLint |
| Android | `phone/android/scripts/test.sh [--device]` | any host with a JDK 21, the Android SDK and NDK 28; `--device` needs an emulator (KVM) |

`phone/ios/scripts/test.sh --device-udid <udid> --team <id>` runs the UI tests on a cabled phone instead of a simulator,
and `phone/ios/scripts/install_device.sh --device-udid <udid> --team <id>` installs the normal app on it. Signing
runs as a job in the Mac user's login session (`in_login_session` in `phone/ios/scripts/lib.sh`), so the login keychain
must have been unlocked once at the Mac. Steps and the phone-side prerequisites are in
[phone_device_testing.md](phone_device_testing.md#install-from-a-build-mac-without-opening-xcode).

`scripts/dev/mac_build.sh <name> [command]` runs a script on the Mac build host over ssh and cleans up after itself
(see its header); one run per name, and the Mac's own Photos library is never touched (its signing key is used only for a device build, and only when the keychain was unlocked there). The scripts
call `build_core.sh`, which builds the Rust core for the targets; nothing else holds a build recipe.

`phone/android/scripts/gate_e2e.sh` and `phone/ios/scripts/gate_e2e.sh` run the whole app on an emulator or a simulator
against a real test server, step by step and with nobody watching, and compare every count with the server (their
headers list the inputs). A real phone is still needed for the camera's code scan, a mobile network and the moment iOS
or Android itself chooses for a background run.

A release round runs both against its own fresh install (tiers `ios-gate` and `android-gate` of
`scripts/test/tiers.toml`). `python -m scripts.dev.phone_gate` makes the seed from public photos, the account file and
the last release's build, forwards the install to the Mac as `https://localhost` over ssh, stops and starts its server
on the gate's `GATE server` lines, and writes one JUnit case per step: a step that did not run is a failure.

### CI

`.github/workflows/phone-ios.yml` (macOS runner) and `phone-android.yml` (Linux runner, KVM) run those same
scripts on a pull request or a push to main that touches `phone/ios/`, `phone/android/`, the phone core crates,
`engine/Cargo.lock`, `contracts/` or the workflow. The core's cargo tests run once, in `ci.yml`'s `native` job.
Neither workflow signs anything. The iOS workflow has two jobs: `test.sh --skip-screens` (lint, Periphery, unit
tests, the UI tests) and `test.sh --screens-only --part K/2` on two runners (the `*ScreenshotTests` walk through every
screen in every state, over 50 minutes on one). Every UI test has a time allowance and the log shows one line per test, so a
stalled test fails by name.

### Releasing

Nothing releases on a push. The coordinator runs a lane on the owner's word, from the app's folder:

```bash
cd phone/ios     && bundle exec fastlane beta       # sign with match (read only), upload to TestFlight
cd phone/android && bundle exec fastlane internal   # sign with the upload key, upload to Play internal testing
```

Run `bundle install` first (`Gemfile.lock` pins fastlane 2.242.0). A lane stops at once and names every missing
environment variable. They are listed in the header of each `Fastfile` and are secrets in CI or the shell,
never in the tree:

| App | Variables |
|---|---|
| iOS | `ASC_KEY_ID`, `ASC_ISSUER_ID`, `ASC_KEY_CONTENT` (App Store Connect API key, base64 of the `.p8`), `MATCH_GIT_URL`, `MATCH_PASSWORD`, `MATCH_GIT_BASIC_AUTHORIZATION` (read access to the private certificates repository), `FASTLANE_TEAM_ID` |
| Android | `PLAY_JSON_KEY_FILE`, `UPLOAD_KEYSTORE_FILE`, `UPLOAD_KEYSTORE_PASSWORD`, `UPLOAD_KEY_ALIAS`, `UPLOAD_KEY_PASSWORD` |

The iOS build number is TestFlight's latest plus one. On Android, the `versionCode` is derived from
`appVersionName` in `phone/android/app/build.gradle.kts` (`major * 1,000,000 + minor * 10,000 + patch * 100 + build`,
each of minor, patch and build 0 to 99), so raising the version raises the code. A second upload of the same version
passes `build_number:N` to `internal` (Gradle's `-PbuildNumber=N`); `internal` refuses a code already on the track.
References: fastlane [match](https://docs.fastlane.tools/actions/match/),
[upload_to_testflight](https://docs.fastlane.tools/actions/upload_to_testflight/),
[upload_to_play_store](https://docs.fastlane.tools/actions/upload_to_play_store/); Apple's
[TestFlight overview](https://developer.apple.com/help/app-store-connect/test-a-beta-version/testflight-overview/);
[Play App Signing](https://support.google.com/googleplay/android-developer/answer/9842756).
