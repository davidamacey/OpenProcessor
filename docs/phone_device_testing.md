# Testing the Cropwright phone apps on a real phone

The Cropwright apps for Android and iPhone back up a phone's photos and videos to your OpenProcessor
library and let you browse that library. This page takes you from a running install to the first backup
on your own phone, and says what to try and how to report what breaks.

These are test builds you make yourself. There is no store listing yet.

## What you need

- An install with the web app (the `cropwright` tier) that your phone can reach: same Wi-Fi, or a
  VPN such as Tailscale. `./openprocessor network status` prints the address people open; it is
  `OP_PUBLIC_URL` in `.env`. To open the web app to your network, run `./openprocessor network lan`.
- The same host also serves the phone upload service on `PHONE_UPLOAD_PORT` (4617). It is published
  where the web app is (`./openprocessor network lan` moves both and serves the same certificate), and the
  phone is told to upload to the host of `OP_PUBLIC_URL`. Allow both ports through the computer's firewall.
- An account on the install that owns a library (the web page is where you make one).
- HTTPS. With the installer's own certificate authority the QR code carries the key the app trusts, so
  there is nothing to install (next section). With a certificate you supplied in `secrets/tls`, a public
  name or Tailscale's, the phone's own trust applies.

## Trust the install's certificate authority

The installer's certificate is signed by a local authority your phone does not know. **You do not have to
install anything on the phone for the app.** The QR code on the Phones page carries the key of the
certificate, and the app trusts exactly that key for that server (a pin: the base64 SHA-256 of the
certificate's public key). Scan the code and connect; the next section is the whole path.

Two things to know:

- The phone browser that opens for sign-in does not use the pin. It warns about the certificate once: on
  an iPhone tap "Show Details" then "visit this website"; on Android choose Advanced, then continue.
  Sign-in then goes on as usual.
- The pin is the key of the certificate the installer made. When `./openprocessor network lan` makes the
  certificate again (this computer's address changed, or you gave another name), scan the code again
  ("This server's certificate is not the one this phone was connected to" in the app says so). A
  certificate you supplied from a public authority needs none of this: the code then carries no key and
  the phone's own trust applies.

To remove the browser warning too, trust the authority on the phone (optional; the Phones page's
"Remove the certificate warning on the phone" shows the same steps, served by your install, with a code
and a link to `/trust/ca.pem` on the web app: the public certificate, never the key):

- **iPhone.** Open the link in Safari, tap Allow to download the profile, then Settings > Profile
  Downloaded > Install; then turn on full trust: Settings > General > About > Certificate Trust Settings >
  Enable full trust for root certificates. A profile installed by hand is not trusted for HTTPS until you
  do this ([Apple: trust manually installed certificate profiles](https://support.apple.com/en-us/102390)).
- **Android.** Download the file and install it as a CA certificate (Settings > Security, "Install a
  certificate" > "CA certificate"; the menu names differ by maker). Android apps do not trust
  certificates added this way unless they ask to; the browser does. The app pins the key from the code, so
  it needs nothing ([Android: network security configuration](https://developer.android.com/privacy-and-security/security-config)).

The file is also `secrets/tls-ca/ca.pem` on the server (never `ca.key`, which stays there). Its
certificates name the LAN addresses and the host name the installer found; if you open the install by
another name, run `./openprocessor network lan --url https://NAME:PORT` so the certificate names it.

## Android

Build the app on a computer with a JDK 21, the Android SDK and NDK 28, Rust, `cargo-ndk` and the Rust
targets `aarch64-linux-android` and `x86_64-linux-android`; `phone/android/scripts/build_core.sh` names
what is missing. From the repository root:

```bash
phone/android/scripts/build_apk.sh
# the file: phone/android/.results/cropwright-debug.apk
```

It is a debug build: the Android Gradle plugin signs it with the debug key, which is all a sideloaded
test build needs ([Android: sign your app, debug mode](https://developer.android.com/studio/publish/app-signing#debug-mode)).
`phone/android/scripts/test.sh --apk-only` runs the same script where a harness allows one command only.

Install it, either way:

- With a cable: on the phone turn on Developer options and USB debugging
  ([Android: run apps on a hardware device](https://developer.android.com/studio/run/device)), then
  `adb install -r cropwright-debug.apk` ([adb](https://developer.android.com/tools/adb)).
- Without one: copy the file to the phone, open it from the Files app and allow "Install unknown apps"
  for that app when Android asks.

Updating is the same command; the data stays.

## iPhone

You need a Mac with Xcode, [XcodeGen](https://github.com/yonaskolb/XcodeGen), and the Rust targets
`aarch64-apple-ios` and `aarch64-apple-ios-sim`, the phone on a cable, and an Apple Account.

```bash
cd phone/ios
scripts/build_core.sh                 # the Rust core as OPPhoneCore.xcframework
cp Local.xcconfig.example Local.xcconfig   # then put your team id in it
xcodegen generate
open Cropwright.xcodeproj
```

In Xcode choose your phone as the run destination and press Run. The first time:

1. On the phone turn on Developer Mode (Settings > Privacy & Security > Developer Mode; it restarts the
   phone) ([Apple: enabling Developer Mode](https://developer.apple.com/documentation/xcode/enabling-developer-mode-on-a-device)).
2. After the first install, trust yourself: Settings > General > VPN & Device Management > your Apple
   Account > Trust.
3. If Xcode says the bundle identifier is not available, change
   `CROPWRIGHT_BUNDLE_ID` in `project.yml` to your own reverse-domain name and run `xcodegen generate` again.

**A free Apple Account** (Personal Team) is enough to test: the app, its App IDs and its provisioning
profile expire after 7 days, and you have to build and install again; at most 3 apps per phone and 3
phones ([Apple: compare memberships](https://developer.apple.com/support/compare-memberships/)). The
data on the phone and the library stay; only the app needs a new install.

**TestFlight** needs the paid Apple Developer Program. Archive in Xcode, upload to App Store Connect,
and invite yourself as an internal tester (up to 100; a build is testable for 90 days, with no
review for internal testers) ([Apple: TestFlight overview](https://developer.apple.com/help/app-store-connect/test-a-beta-version/testflight-overview)).
It saves the weekly reinstall and installs on a phone you do not plug in. It is not set up in this
repository yet: you make the App Store Connect record yourself.

### Install from a build Mac without opening Xcode

`scripts/dev/mac_build.sh` builds on a Mac over ssh and cleans up after itself (its header says how). With the phone on a cable,
unlocked, Developer Mode on:

```bash
scripts/dev/mac_build.sh <name> phone/ios/scripts/install_device.sh --device-udid <udid> --team <team id>
```

`<udid>` is the phone's in `xcrun devicectl list devices`; `<team id>` is your Apple development team. It builds the
normal app (a release core and the Release configuration), installs it and prints the installed bundle. It starts
nothing, signs nothing in and backs nothing up. `--debug` is faster to build and slower to run. Remove the app with
`xcrun devicectl device uninstall app --device <udid> io.github.davidamacey.cropwright`.

Signing runs as a job in the Mac user's login session, so the login keychain must have been unlocked once at the Mac
itself (Terminal there: `security unlock-keychain ~/Library/Keychains/login.keychain-db`, and
`security set-keychain-settings ~/Library/Keychains/login.keychain-db` for no auto-lock). An ssh session alone cannot read
the signing key and Xcode stops with `errSecInternalComponent`. No password is typed, stored or read by the scripts.

The UI tests run on the same phone in stub mode (bundled public samples, nothing of the phone's library is read):

```bash
scripts/dev/mac_build.sh <name> phone/ios/scripts/test.sh --device-udid <udid> --team <team id> --ui-class HdrUITests --ui-class LiveTextUITests
```

The phone must stay unlocked and awake for the whole run (a few minutes); Xcode waits when it locks. The app and the
test runner stay on the phone afterwards; remove them with `devicectl device uninstall app` (the runner's bundle id
ends in `.uitests.xctrunner`). Device-only rows skip on a simulator by design.

## Pair the phone with the library

1. In the web app, signed in on the computer, open the library, then Phones, then "Connect a phone" (a new,
   empty library offers the same button under "No photos yet"). If your sign-in is older than ten minutes it
   asks you to confirm it is you first. It shows a QR code with the server address, the library, a one-time
   pairing code and, for an install with its own certificate authority, the key of its certificate; and
   the same text to copy. The code works for five minutes and one phone.
2. In the app, on the Connect screen, tap "Scan QR code" (allow the camera). The code is the whole trust
   step: nothing is installed on the phone. The app asks "Join <library> as <account>?". Tap "Join".
3. Back on the computer the dialog names the phone ("Anna's iPhone (iOS)"). Check it is yours and tap
   "Approve" ("Deny" turns it away). The phone connects within a few seconds; it never sees your password
   and receives a key that belongs to this phone alone.
4. No computer at hand, or a code without a pairing (or typing the server address and tapping "Check server",
   which uses the phone's own trust and needs a certificate from a public authority)? Tap "Sign in" (or "Sign in
   instead" on the Join question). The phone's browser opens the server's connect page; sign in there and approve
   the phone. The browser hands you back to the app.
5. The library the code names is chosen for you and the app lands on it; only a code without a library asks
   you to pick one under "Back up into". The phone appears on the Phones page.

To end it: "Forget" on the Phones page (the key stops working at once), or Sign out in the app.

## What to try

In this build:

- **Backup.** Backup tab: allow access to all photos and videos, and to photo locations (without that
  Android removes the place from every photo it hands over, so the copy would not be your original).
  Tap "Back up now". Watch Backed up, Waiting and Failed. In the web app the photos arrive in the library,
  the phone's Phones row shows the last backup, and a photo opens to its original unchanged. Kill the
  app or switch the phone to airplane mode in the middle and start it again: it goes on from where it
  stopped and never stores a photo twice. Try "Wi-Fi only" and "Allow cellular data" in Settings. On
  Android the system decides when background backup runs (about every 6 hours at best); on iPhone the
  system decides when background tasks run too. Back up now is the sure way.
- **Browse.** Photos (the timeline), Albums, Favourites, the viewer, the info sheet, "Show original".
  Compare a few photos with the web app: same favourites, same albums. Hide a photo or a person in
  the web app (an exclusion), then use "Check again": it must disappear from the phone.
- **Offline.** Open the app in airplane mode and note what shows and what the app says about it; it
  must say so in words, never a blank screen.
- **Connect and forget.** Pair, press Forget on the Phones page, and note what the app says next. On iPhone the
  Backup tab offers "Connect again".
- **Change library and sign out.** With two libraries, use Settings, "Change library" while a backup runs: the
  old library's Phones page loses the phone, the new one gains it, and you are not asked to sign in. Sign out and
  check the phone's key is gone from your Account page under "API keys".
- **A large backup and a lost network (iPhone).** Back up more than 1 GB from one tap and keep the app open: it
  goes on until nothing waits. Switch Wi-Fi off in the middle and on again: it starts again by itself. Close the
  app during an upload and open it later.
- **Free up space.** Choose a number of days under "Free up space after", check the offered count and size,
  confirm, and find the photos in Recently Deleted (iPhone). Set "Never" and check the screen says it is off.
  Use photos you have a second copy of.
- **Delete sync.** Switch on one direction at a time and check that every act asks first.
- **Shared albums, readings and titles.** Open an album shared with you, and a photo's info sheet after the
  phone has read it ("Read on your phones"). On iPhone also try HDR photos, Live Text and memory title drafts.

## Runbook: the next session on the phone

Open items for a session with the owner's iPhone on a cable (an iPhone 14 Pro on iOS 27.2 at the last run):

1. Plug in, unlock, and under Settings > Display & Brightness > Auto-Lock choose Never for the session (put it back
   after). Developer Mode stays on. The Mac's login keychain must have been unlocked once (see above).
2. Device UI rows, from the repository root:
   `scripts/dev/mac_build.sh c-device phone/ios/scripts/test.sh --device-udid <udid> --team <team id> --ui-class HdrUITests --ui-class LiveTextUITests`.
   Last result (6 Dec, iPhone 14 Pro, iOS 27.2): the Live Text test passes. The HDR badge failures were the sample: a probe
   with `UIImageReader` (`prefersHighDynamicRange`, the app's own setting) read the real gain-map files as HDR
   (`apple_gainmap_v1.jpg`, `seine_sdr_gainmap_srgb.jpg`, both AVIFs) and the 16x16 `gainmap_hevc_16x16.heic` as standard
   range, so the tests now use `apple_gainmap_v1.jpg`. If a badge test fails again, repeat that probe before touching the app.
3. The Foundation Models availability probe and the PhotoKit upload-extension spike (RN17 step 2) live as a throwaway
   project in the working tree's `.claude/tmp/rn17/` (not tracked): `spike_run.sh testProbe` reads the availability and
   decodes the samples; then start the throwaway tusd (`-enable-experimental-protocol`) and its logging proxy on the
   LAN address, run `testSetup` (creates the album "OP public test" from four public samples and enables the
   extension), watch the proxy log for the system's `OPTIONS` and `POST` headers, any `104` and the job limit, run
   `testStatus` now and then, and finish with `testTeardown`. Settings > Developer > Photos > "Resource Upload Test
   Mode" is the owner's switch; without it the system may take long to run the extension.
4. A UI test run leaves its Debug build of the app on the phone. When the owner is to use the app, reinstall the normal
   Release build with `install_device.sh` (above) as the last step.
5. End of the session: uninstall the spike app and the test runners, confirm the album is gone, delete the spike's
   copy on the Mac, stop tusd and the proxy, and write the findings into `docs/research/phone_stack_note.md`
   section 15.

## Report a problem

Open an issue at <https://github.com/davidamacey/OpenProcessor/issues> with:

- the platform and version of the phone and OS (Settings > About), the app version (the app's
  Settings > About > Version), the install's version (`./openprocessor version`);
- what you did, what you expected, what happened, and the time it happened;
- the words of any error on the screen, and the Phones page row of that phone (its last error);
- the server logs of that time: `./openprocessor logs api` and `./openprocessor logs phone-upload`;
- on Android, `adb logcat -d` right after it happened; on iPhone, the console of the phone in Xcode
  (Window > Devices and Simulators > Open Console).

Leave out photos, passwords and keys. If a file will not back up, name its kind (photo, video, Live
Photo, motion photo, format) and size, which the Failed list shows.
