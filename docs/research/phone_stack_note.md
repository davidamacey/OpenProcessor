# The phone stack: resumable uploads, the Rust core, build and signing (chapter 16, stage 0)

Date: 1 December 2026. Base: `int/ch16` at fba76202c. Host of this note: the Linux dev host; no Mac and no Docker were used
(lane rules), so **nothing here was measured on a device, a simulator or a running tusd**. Every fact below is read from an
official page, release or source file on the day named, and every measurement the card asks for is listed in section 5 as
**NOT MEASURED** with the exact command, for the coordinator's wave on the Mac build host (owner action O4) and a Docker host.
Pages were read through a fetch tool that summarises a page; quotation marks mark only what the tool returned verbatim, and
where a page did not load or did not say, the point is in section 6 as open. Public documents only; nothing private.

## 1. Result in one paragraph

tusd 2.10.4 (released 26 November 2026) is the latest release, serves the IETF draft's interop versions **3 to 6** behind
`-enable-experimental-protocol`, answers `OPTIONS` with `Upload-Limit` and a `104` with `Location`, `Upload-Draft-Interop-Version`
and `Upload-Limit` on creation (read in `pkg/handler/unrouted_handler.go`), and every flag the interface uses exists in its
`cmd/tusd/cli/flags.go`. Apple's URLSession sends interop 3 (iOS 17), 5 (iOS 18.0) and 6 (iOS 18.1 and later), per the tus project's table; **iOS 26
is not documented and must be measured** (the one finding that can stop decision D3). Four findings change the interface (section 7):
`pre-finish` is **not** in tusd's default hook events; the hook timeout flag is a Go duration; `AVURLAssetHTTPHeaderFieldsKey`
is **not a documented API** (Apple staff call it unsupported), so IOS3 cannot rely on it; and Apple's debugger commands for
background tasks work **only on a device**, so no simulator test can start a `BGTask`.

## 2. tusd 2.10.4 (read 1 December 2026)

| Fact | Source and version |
|---|---|
| Latest release is v2.10.4, 26 Nov 2026 (gcsstore offsets fix, upload-id rejection in azure/gcs/s3 stores, Docker GCS fix); v2.10.3, 23 Nov 2026, fixes two security advisories (path traversal through upload ids; unauthenticated DELETE in gcsstore) | [releases](https://github.com/tus/tusd/releases) |
| The image index `tusproject/tusd:v2.10.4` has digest `sha256:ec682f1113ec5a2855fd537a8c8316a6cef6060c945272396e5199a231693027` (OCI image index, read from the Docker Hub registry's `Docker-Content-Digest` header on 1 Dec 2026) | `registry-1.docker.io/v2/tusproject/tusd/manifests/v2.10.4` |
| The image's final stage is `alpine:3.24.3`; it creates group and user `tusd` (uid and gid 1000) and sets `USER tusd`; `EXPOSE 8080`; `ENTRYPOINT ["/usr/local/share/docker-entrypoint.sh"]`; `CMD [ "--hooks-dir", "/srv/tusd-hooks" ]` (our flags replace the `CMD`); no `VOLUME`; `/srv/tusd-data` is the workdir owned by `tusd`. **So `volumes-init` must make `/data/store/phone-uploads` writable by uid 1000** | [Dockerfile at v2.10.4](https://github.com/tus/tusd/blob/v2.10.4/Dockerfile) (the entrypoint script was not readable at that path: 404; whether it changes ownership is open) |
| `-hooks-http` string; `-hooks-http-forward-headers` string (comma list); **`-hooks-http-timeout` is a Go `time.Duration`, default `15s`** (so the value form is `60s`, not `60`); `-hooks-http-retry` int default `3`; `-hooks-http-backoff` duration default `1s`; `-hooks-enabled-events` string, default `pre-create,post-create,post-receive,post-terminate,post-finish`; `-enable-experimental-protocol` bool default false; `-tls-certificate`, `-tls-key` string; `-tls-mode` default `tls12` (`tls13`, `tls12-strong`); `-max-size` int64 default 0 (no limit); `-port` default `8080`; `-base-path` default `/files/`; `-upload-dir` default `./data`; `-behind-proxy` bool default false | [`cmd/tusd/cli/flags.go` at v2.10.4](https://github.com/tus/tusd/blob/v2.10.4/cmd/tusd/cli/flags.go) and the [configuration page](https://tus.github.io/tusd/getting-started/configuration/) (TLS: the certificate file must hold the full chain; the key must not be passphrase-protected) |
| **No flag in `flags.go` expires or cleans unfinished uploads** (the nearest are `network-timeout` 60s, `shutdown-timeout` 10s, `acquire-lock-timeout` 20s, `request-completion-timeout` 10s, two file-lock poll intervals): the daily sweep task stays, as the interface says | same file, v2.10.4 |
| Seven hooks: pre-create, post-create, post-receive, pre-finish, post-finish, pre-terminate, post-terminate; "Not all hooks are enabled by default"; **pre-finish and pre-terminate are off by default**, so `-hooks-enabled-events pre-create,pre-finish,post-terminate` (the interface's list) is right and must name `pre-finish` | [hooks page](https://tus.github.io/tusd/advanced-topics/hooks/) |
| An HTTP hook is one `POST` with a JSON body; the client's headers are in `HTTPRequest.Header`; `-hooks-http-forward-headers X` sets `X` as a real header on the hook request ("`-hooks-http-forward-headers Cookie`" is the page's example); default timeout 15 s; response content limited to 5 KiB; "retry 3 times on a 500 or network error, with a 1 second backoff" | hooks page |
| A pre-create, pre-finish or post-receive hook answers with `HTTPResponse` `StatusCode`, `Body`, `Header` ("additional HTTP headers"); the page's example shows a `Link` header from pre-finish reaching the client; "there is currently no method for re-fetching the result of the `pre-finish` hook"; pre-finish blocks, so "long execution time may impact the user experience". In the source `emitFinishEvents` merges the callback's response into the one `sendResp` writes | hooks page; `pkg/handler/unrouted_handler.go` |
| IETF draft path: `usesIETFDraft` needs the interop header **and** `EnableExperimentalProtocol`; accepted interop values are exactly `"3"`, `"4"`, `"5"`, `"6"` (anything else gives an empty version); creation (`PostFileV2`) sets `Location`, `Upload-Draft-Interop-Version`, `Upload-Limit` and writes a literal `104` before the final answer; `OPTIONS` answers 200 with `Upload-Limit` (`min-size=0`, plus `max-size` when `-max-size` is set); `HEAD` answers 204 with the version and limits; `PATCH` needs `Content-Type: application/partial-upload` from interop 6 on, not for 3 to 5 | `unrouted_handler.go` (the card's "104 and `Upload-Limit`" row: **confirmed in source, not yet on the wire**) |
| tusd serves drafts -01 to -05 = interop 3, 4, 5, 6, 6 | [tus/rufh-implementations](https://github.com/tus/rufh-implementations) |
| `-max-size` was not enforced on IETF-draft creates in earlier releases ([issue 1386](https://github.com/tus/tusd/issues/1386)); v2.10.1 (16 Sep 2026) notes "Enforce MaxSize on IETF draft upload creates", so 2.10.4 has the fix; the quota check in `pre-create` stays our own control either way | releases page, issue 1386 |

## 3. The IETF draft and Apple's URLSession (read 1 December 2026)

| Fact | Source |
|---|---|
| The draft is `draft-ietf-httpbis-resumable-upload-16`, dated 23 Nov 2026 (datatracker: latest revision 2026-11-22), "In WG Last Call", expires 27 May 2027. Appendix B: "The current interop version is 11." Clients send `Upload-Draft-Interop-Version`; servers must not send a `104` when it is missing or different. The page gives no table from revision to number | [datatracker](https://datatracker.ietf.org/doc/draft-ietf-httpbis-resumable-upload/) |
| URLSession speaks: draft -01 = interop 3 on iOS 17.x and macOS 14.x only; -02 = 4 not supported; -03 = 5 on iOS 18.0 and macOS 15.0 only; -04 and -05 = 6 since iOS 18.1 and macOS 15.1. iOS 26: **no entry** | [tus/rufh-implementations](https://github.com/tus/rufh-implementations) (no dates on the page) |
| `uploadTask(withResumeData:)`: iOS 17.0+; "The server must support the latest resumable uploads Internet-Draft"; if resuming from a file, "the file must still exist and be unmodified", otherwise `urlSession(_:task:didCompleteWithError:)` is called; returns nil for invalid resume data | [Apple](https://developer.apple.com/documentation/foundation/urlsession/uploadtask(withresumedata:)) |
| Background sessions: "Only upload tasks from a file are supported (uploads from data instances or a stream fail after the app exits)"; one fixed identifier is enough; `sessionSendsLaunchEvents` is true by default; the app relaunches after a system termination and recreates the session with the same identifier; `application(_:handleEventsForBackgroundURLSession:completionHandler:)` stores the handler and `urlSessionDidFinishEvents(forBackgroundURLSession:)` runs it on the main queue. **The page says nothing about a user force-quit** | [Downloading files in the background](https://developer.apple.com/documentation/foundation/downloading-files-in-the-background) |
| ATS "requires that all HTTP connections made with the URL loading system ... use HTTPS" and adds checks on top of normal trust evaluation; `NSAllowsLocalNetworking` exists as a global exception. The page does not say what ATS does with a self-signed certificate, and the task-challenge page does not say whether a server-trust challenge reaches a delegate for a task in a background session while the app is not running | [NSAppTransportSecurity](https://developer.apple.com/documentation/bundleresources/information-property-list/nsapptransportsecurity), [urlSession(_:task:didReceive:completionHandler:)](https://developer.apple.com/documentation/foundation/urlsessiontaskdelegate/urlsession(_:task:didreceive:completionhandler:)) |
| BackgroundTasks debugging: `e -l objc -- (void)[[BGTaskScheduler sharedScheduler] _simulateLaunchForTaskWithIdentifier:@"TASK_IDENTIFIER"]` and `..._simulateExpirationForTaskWithIdentifier:...`; "The debug functions work only on devices"; they are private, and a reference to them in a submitted app is cause for rejection | [Starting and terminating tasks during development](https://developer.apple.com/documentation/backgroundtasks/starting-and-terminating-tasks-during-development) |
| `BGTaskScheduler`: iOS 13+; `register(forTaskWithIdentifier:using:launchHandler:)`, `cancel`, `getPendingTaskRequests`; the fetch tool's summary also said `submit(_:)` is deprecated in favour of `submitTaskRequest(_:completionHandler:)`: **doubtful, re-read before IOS2 uses it** | [BGTaskScheduler](https://developer.apple.com/documentation/backgroundtasks/bgtaskscheduler) |
| `BGTaskSchedulerPermittedIdentifiers` (array of strings in `Info.plist`): the key's own page did not load in this session. The review's item stays open | [key page](https://developer.apple.com/documentation/bundleresources/information-property-list/bgtaskschedulerpermittedidentifiers) |
| **`AVURLAssetHTTPHeaderFieldsKey` has no page in Apple's documentation** (the documentation data URL answered 404; a search of developer.apple.com finds only Developer Forum threads). In those threads an Apple reply says it "is not a supported API" and suggests `AVAssetResourceLoader` for custom headers; posters report that the loader's delegate is not called for `https` URLs (a custom scheme is needed), that header fields reach AVPlayer but not AirPlay, and that App Review may object. `AVURLAssetHTTPCookiesKey` is the documented sibling | forum threads [671139](https://developer.apple.com/forums/thread/671139), [20421](https://forums.developer.apple.com/thread/20421), [723528](https://developer.apple.com/forums/thread/723528), [83560](https://developer.apple.com/forums/thread/83560) |

## 4. UniFFI, XcodeGen, fastlane (read 1 December 2026)

| Fact | Source |
|---|---|
| UniFFI **0.33.0** is the newest stable crate (created 25 Nov 2026; 0.32.2 and 0.32.1 before it) | [crates.io](https://crates.io/crates/uniffi) (API read) |
| Library mode: build the cdylib, then `cargo run --bin uniffi-bindgen generate --library <path to the built library> --language <lang> --out-dir <dir>`; the library extension is `.dylib` on macOS. The `uniffi-bindgen` binary is a `[[bin]]` that calls `uniffi::uniffi_bindgen_main()` (single crate, run with `--features=uniffi/cli`), or a workspace crate named `uniffi-bindgen` that depends on `uniffi` with the `cli` feature (run `cargo run -p uniffi-bindgen`). The page's own example uses a placeholder version, `0.XX.0`. The Swift output is C headers, a modulemap and a Swift file. The Swift overview page names a known gap: async code does not conform to `Sendable` (issue 2448) | [foreign language bindings](https://mozilla.github.io/uniffi-rs/latest/tutorial/foreign_language_bindings.html), [Swift overview](https://mozilla.github.io/uniffi-rs/latest/swift/overview.html) (the manual's version is not printed on the pages; the xcframework page and the async page were not read) |
| XcodeGen **2.49.0**, published 25 Nov 2026. Minimal spec: `name`; each target needs `type` and `platform`; `options.deploymentTarget`, `options.bundleIdPrefix`; `info:` with `path` and `properties` writes the `Info.plist`; do not mix the simple `settings` map with `base`, `configs`, `groups` ("silently ignored") | [releases API](https://api.github.com/repos/yonaskolb/XcodeGen/releases/latest), [ProjectSpec.md](https://github.com/yonaskolb/XcodeGen/blob/master/Docs/ProjectSpec.md) |
| fastlane **2.242.0**, published 16 Nov 2026. `match`: `type` appstore, adhoc, development (default), enterprise and others; storage git (default), Google Cloud Storage or S3; `readonly` is recommended on CI; takes `api_key` or `api_key_path`; API-key auth cannot be combined with `offline_profile`. `app_store_connect_api_key` takes `key_id`, `issuer_id`, `key_filepath` (the `.p8`, "cannot be downloaded again"), `duration` at most 1200 s; **pilot and match accept the key; gym is not in the page's table**. The key is a Team Key made under Users and Access, Integrations | [releases API](https://api.github.com/repos/fastlane/fastlane/releases/latest), [match](https://docs.fastlane.tools/actions/match/), [App Store Connect API](https://docs.fastlane.tools/app-store-connect-api/) |

## 5. What was NOT measured, with the commands (for the coordinator's wave)

None of these ran in this lane. Each names what to record. Spike code goes under `.claude/tmp/rn16/` (Linux) and
`~/opbuild/spikes/` on the Mac (the build user's home; remove it with the run's cleanup), and is deleted after.

1. **tusd on the wire** (Docker host; start `tusproject/tusd:v2.10.4@sha256:ec682f11...3027` with the interface's flags and a hook endpoint that logs):
   record `docker run --rm tusproject/tusd:v2.10.4 --help` for every flag used; `docker image inspect` for `User`;
   `curl -i -X OPTIONS` and `curl -i -X POST` with `Upload-Draft-Interop-Version: 6` (expect `Upload-Limit` and a 104); the same with 7 and 11
   (expect refusal or fall-back to tus 1.0: record which); a pre-finish hook that waits 60 s with `-hooks-http-timeout 90s`
   (does the client's `PATCH` stay open, does a response header set by the hook arrive, does `-network-timeout` 60s cut it);
   TLS with a self-signed certificate (`-tls-certificate`, `-tls-key`, `curl --cacert`); a request with `Authorization` arriving at the hook as a header.
2. **iOS interop version** (Mac, simulator on the newest iOS 26.x runtime and on an iOS 18.x runtime if Xcode can install one): a short Swift spike uploads 50 MB of
   random bytes (`head -c 52428800 /dev/urandom`) with `uploadTask(with:fromFile:)` to the tusd above, cut for 10 s by stopping the container; record the
   `Upload-Draft-Interop-Version` and headers the request carried, whether it resumed, then repeat in a background session and record
   what a force-quit does (`xcrun simctl terminate`, then relaunch). **Stop rule: if no iOS version sends 3 to 6, report to the coordinator at once.**
3. **UniFFI to an xcframework** (Mac): a crate with one `async fn`, `cargo build --release --target aarch64-apple-ios`, `aarch64-apple-ios-sim`, `x86_64-apple-ios`;
   `uniffi-bindgen generate --library`; `xcodebuild -create-xcframework`; link it in the spike app and call it. Record the commands, sizes and times
   (the three target names are from Rust's platform list; whether `x86_64-apple-ios` is still wanted on an Apple-silicon-only host is the coordinator's call).
4. **XcodeGen and fastlane** (Mac): a 20-line `project.yml`, `xcodegen generate`, `xcodebuild archive` with signing off; record the tool versions
   (`xcodegen --version`, `fastlane --version`, `xcodebuild -version`). Signing waits for owner actions O1 to O3.
5. **AVPlayer and a bearer header** (IOS3's decision): on the simulator, `AVURLAsset` with the undocumented key against a stub that logs request headers,
   and an `AVAssetResourceLoaderDelegate` on a custom scheme that serves ranges. Do this only to choose between the options in section 7; do not ship the undocumented key.

## 6. Open points (named, not hidden)

- iOS 26's interop version (step 2). Whether tusd treats interop 7 to 11 as tus 1.0 or refuses (step 1).
- Whether a pre-finish hook of 60 s keeps the final `PATCH` open and its response headers reach the client (step 1); `network-timeout` 60s may cut it.
- A background `URLSession` and a self-signed certificate: whether the challenge reaches the app when it is not running, and what ATS does. Until measured, **the note's
  "self-signed" paragraph is: do not rely on it; the real certificate (owner action O3b) is the default, local-network trust only as a development aid.**
- Whether the image's entrypoint script changes ownership of the upload folder (the file was not readable at the tag).
- The `Info.plist` key `BGTaskSchedulerPermittedIdentifiers` (page did not load) and whether `submit(_:)` is deprecated.
- Force-quit behaviour of background uploads; the page is silent.
- `deleteAssets` confirmation text and the 30-day Recently Deleted period (IOS4 records them; not a page read here).
- UniFFI's async functions in Swift 6 and the xcframework page; read at the start of PC16b.
- The tusd PhotoKit-extension row (`Upload-Limit` and `104` through the extension) stays gated on the chapter 17 device spike.

## 7. What changes in the interface (for the coordinator's change note to sections 7, 13, 14 and 18)

1. Section 7.1: add the digest `sha256:ec682f1113ec5a2855fd537a8c8316a6cef6060c945272396e5199a231693027`; write the timeout as a duration (`-hooks-http-timeout 90s` once measured; the default is `15s`);
   keep `pre-finish` in `-hooks-enabled-events` (it is off by default); `volumes-init` makes `/data/store/phone-uploads` owned by uid 1000 (`tusd`) with group write for the front's user;
   mention `-network-timeout` (default `60s`) as the flag to check against a long pre-finish.
2. Section 7.5: expiry flag absent in v2.10.4: the sweep task stays (confirmed from `flags.go`, to re-confirm with `--help` in step 1).
3. Section 7.6: interop 3 to 6 is what tusd accepts; the app must send what URLSession sends and not set the header itself; iOS 26 measured in step 2.
4. IOS3 (video and Live Photo playback): **`AVURLAssetHTTPHeaderFieldsKey` is not a documented key**; the options are (a) an `AVAssetResourceLoader` on a custom scheme that adds the header and serves byte ranges, (b) a short-lived signed media URL
   issued by L-DV (a server change), (c) for small clips, download the file with `URLSession` and play the local file. The coordinator chooses; none is "send the header through the asset options".
5. IOS2 test plan: `BGTaskScheduler` launches cannot be simulated on the simulator (Apple: the debug commands work only on devices), so the gate row for background planning is a device row or a unit test of the planner with the system call stubbed.
6. Section 14: the Mac build tool is described in section 8 below; IOS1's `test.sh` and `screens.sh` must honour its environment.
7. Section 18: record that RN16 wrote no spike result and why; the four spike steps are owed to a wave.

## 8. The Mac build tool (written in the hub, not in this repository)

`artifacts_local/plan_hub/tools/mac_build.sh` (with `mac_build_remote.sh` and its offline test `test_mac_build.sh`), as INTERFACE sections 14 and 18 require:
`mac_build.sh [--dry-run] <lane> <command>` sends the worktree's tracked files of `phone/`, `native/` and `contracts/` (tar over ssh) to the **build user's** home
on the Mac, runs `phone/ios/scripts/test.sh` or `screens.sh` there (timeout 1,800 s, the most allowed), copies the results to
`artifacts_local/reports/lanes/<lane>/mac/`, and cleans in a trap on both ends: the clone, the lane's simulators, its locks, and (when no other lane builds) every simulator and its data,
DerivedData and the Xcode, SwiftPM and cargo caches of that user. One build per lane (a lock), two lanes at once at most (two slots). The Mac side refuses to run as any user but the build user;
it never reaches another account or the Photos library. `mac_build.sh --check-clean` prints `CLEAN` or `DIRTY ...` (exit 0 or 1): the gate row after a run.
The scripts the lanes write must create simulators named with the simulator prefix the Mac build tool puts in its environment, keep DerivedData in the DerivedData folder it names, results in the results folder it names, and nothing elsewhere.
Exit codes: the command's own; 90 lane already building, 91 no free slot, 92 wrong user, 93 not clean afterwards, 94 clone not unpacked, 124 timeout.
Its offline test (a fake ssh and a fake `xcrun` that run the Mac side in a temporary home) covers: refusals, dry run, a good run, a failing command, timeout, interrupt, a busy lane, a stale lock, full slots,
a lane beside a running one, a wrong user, and "Photos library untouched"; it was seen failing when the cleanup or the caller's trap was removed.
