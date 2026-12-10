# Upstream findings: the ledger

This ledger lists every problem in someone else's code that the v0.8.0 work hits and that may deserve
an issue or pull request upstream. It covers NVIDIA `cuda-rust` (cuda-oxide, cuTile Rust) and the
avencera crates (`cudakit`, `sam3rs`). Nothing is sent upstream from here without the owner's yes.
Every row must clear the bar below first.

OpenTranscribe keeps its own ledger for the avencera crates: `engine/upstream/UPSTREAM_PRS.md` and
`docs/design/v080_upstream_proposals.md` in that repository. Both projects share one cudakit line,
`shared/v080`, and send each other every generic finding with its commit.

## The bar before anything is submitted

1. **Not already known.** Search the upstream issues and pull requests, open and closed (`gh search
   issues --repo NVIDIA/cuda-rust ...`). The cudakit author has already filed cuda-oxide issues
   1462 to 1468: sm_75 intrinsic floors, `sync_threads` ordering, shipping prebuilt kernels, LDS
   immediate folding, and `#[nounroll]`. Link to an existing issue rather than file a duplicate.
2. **Still present on the newest release.** Reproduce it on the newest cuda-oxide release. Today
   that is v0.5.0, commit `32b93c104dc6e6445a9884f8e16f4862f2da951f`, on stable Rust 1.99.1. A
   problem that only the old pin `918bbde` shows is recorded as fixed, not submitted.
3. **A minimal reproducer.** A standalone kernel crate of a few dozen lines that builds with
   `cargo oxide build`. Include the exact command, the PTX or ptxas output that shows the problem,
   and the expected result. Do not attach our project code.
4. **Proven by a test.** The test fails without the fix and passes with it, on the host where that
   is possible. If only a device can show it, the device leg runs on our own card and the result
   is recorded here.
5. **Our own end-to-end build passes on the workaround or the patch.** This follows OpenTranscribe's
   rule of 5 Dec, so that upstream never gets early or wrong code.
6. **Documented.** The row below links a proposal section with the issue or PR text: the problem,
   the reproducer, the measured effect (for example SASS instruction counts or registers), the fix
   and the test.
7. **Upstream's process.** Every commit to NVIDIA `cuda-rust` needs a DCO `Signed-off-by` line
   (`git commit -s`), per its CONTRIBUTING.md. A pull request starts as an issue unless the fix is
   trivial. Upstream PRs to avencera wait until after OpenTranscribe's release.
8. **The owner approves each submission**, by name, before any push, fork or issue.

## Ledger

| ID | Project | Finding | Seen on (pin) | Still on v0.5.0? | Known upstream? | Reproducer | Test | Our workaround (commit) | Status |
|---|---|---|---|---|---|---|---|---|---|
| U1 | cuda-oxide | Two `#[device]` generic fns with the same name in different modules, instantiated alike, fail export: "multiple functions ... normalize to `@runmEB4_`" | 918bbde | No: builds on v0.5.0 | No issue found (searched "normalize to", "Export failed multiple functions") | 25-line crates, old and new pin (toolchain lane scratch) | builds on v0.5.0, fails on 918bbde | unique helper names in attn (no longer needed) | Fixed upstream, not submitted (bar item 2) |
| U2 | cuda-oxide | The hidden unroll marker changed form in v0.5.0: `__unroll_config::<N>()` became `__unroll_config(const { __unroll_factor(N) })`; code that emits the old form fails with compile errors | v0.5.0 | Intended change | Release notes cover the unroll policy change | sam3rs kernels (266 errors before the fix) | sam3rs kernels build after the fix | sam3rs branch `op/oxide-v0.5.0` 1bece65 | Not a bug; recorded for anyone porting kernels |
| U3 | prost-reflect 0.16.5 | `DescriptorPool` text-format parsing rejects a message list without a colon (`input [ { ... } ]`), the form Triton's own `config.pbtxt` files use and the protobuf text-format spec allows | 0.16.5 | Not checked on a newer release yet | Not searched yet | Any Triton `config.pbtxt` with `input [ {` | `frame_engine` `config_tests.rs` (all 15 tracked configs fail without the pass) | a colon-inserting pre-pass in `frame_engine/src/repository/config.rs` (lane v8-p51-residency) | Candidate: needs bar items 1-3 and the owner's yes |
| U4 | LibRaw | Upgrade watch, not a defect: after 0.22.3 watch the releases for Nikon HE (high-efficiency) NEF, the Z5_2 and Z50_2 bodies, and the TALOS security fixes; each release changes `engine/crates/libraw_sys/LibRaw` and `VERSION` only, then `scripts/codegen/libraw_bindings.sh`, then the R-lane RAW tests | 0.22.3 | n/a | LibRaw changelog (`Changelog.txt`) | n/a | `libraw_sys` tests; the RAW parity rows of plan 08 | the unmodified 0.22.3 source (lane v8-libraw-sys) | Watch |

The toolchain move to v0.5.0 found no problem that is still present on v0.5.0. The kernel build of wave 1
adds rows as it reports generic workarounds with their commits.
