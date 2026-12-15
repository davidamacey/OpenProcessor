---
sidebar_position: 3
title: Code quality gates
---

# Code quality gates

Every language in the repository has a formatter, a linter and, where a tool exists, a dead-code
check. They run as pre-commit hooks on the files of that language (a Python-only commit pays nothing
for the Rust ones) and again in CI. Install the hooks once with `.venv/bin/pre-commit install`;
`.venv/bin/pre-commit run --all-files` runs every one of them.

| Language | Formatter | Linter | Unused code | Configuration |
|---|---|---|---|---|
| Python | ruff format | ruff, mypy, bandit | vulture (`check_vulture.py`) | `pyproject.toml` |
| TypeScript, Svelte | prettier | eslint, svelte-check | knip, `knip --production` | `frontend/.prettierrc`, `frontend/eslint.config.js`, `frontend/knip.json`, `frontend/knip.production.jsonc` |
| Rust | rustfmt | clippy (pedantic), cargo doc, cargo deny | rustc `dead_code` through clippy, `check_rust_unused_pub.py` for `pub` items nothing names, cargo-shear for dependencies | `engine/rustfmt.toml`, `engine/Cargo.toml`, `engine/clippy.toml` |
| Swift | swift-format | SwiftLint | Periphery | `phone/ios/.swift-format`, `.swiftlint.yml`, `.periphery.yml` |
| Kotlin | ktlint | Android Lint, compiler warnings as errors | the compiler | `phone/android/gradle/libs.versions.toml` |
| C++ | clang-format | clang-tidy in the image build | none | `engine/video_engine/.clang-format`, `.clang-tidy` |
| Go | gofmt (through golangci-lint) | golangci-lint | its `unused` linter | `scripts/bench/ingest_go/.golangci.yml` |
| Shell | shfmt | shellcheck | none | arguments of the `shfmt` hook in `.pre-commit-config.yaml` |
| Dockerfile | none | hadolint | none | `.hadolint.yaml` |
| YAML | none | yamllint | none | `.yamllint.yaml` |
| GitHub workflows | none | actionlint | none | none |
| TOML | taplo | taplo format check, the TOML parser | none | `.taplo.toml` |
| Markdown | markdownlint (`--fix`) | markdownlint-cli2 | links and routes (`check_docs_vs_code.py`) | `.markdownlint-cli2.yaml` |
| JSON | prettier (`frontend/` only) | the JSON parser, with duplicate keys refused | none | none |
| SQL | none | plan tests as the application role, the row-level-security guard | none | none |

## What a rule means

- **A finding is fixed, not recorded.** There is no baseline that hides a finding. The ratchets in
  `scripts/codegen/` only shrink.
- **A suppression carries its reason.** In Rust that is `#[expect(lint, reason = "...")]`, which also
  fails when the lint no longer fires. In Python it is `# noqa: CODE  # why`. A lint switched off for
  the whole tree is listed with its reason next to the setting.
- **Formatting is not discussed in review.** The formatter's output is the style.

## Rust

`engine/Cargo.toml` denies `clippy::pedantic` for every crate and names the lints it allows, each with
a comment. A few members of the nursery group are denied one by one. `cargo shear` fails a commit that
leaves a dependency unused or a source file out of every module tree. The generated gRPC code names
`prost` and `tonic-prost`, which a text scan cannot see; the workspace metadata lists them with the
reason.

Install the two cargo tools once, at the versions the hooks and CI use:

```bash
cargo install --locked cargo-deny@0.20.2
cargo install --locked cargo-shear --version 1.14.1
```

## Swift

Periphery finds Swift code nothing calls. It runs on the Mac build host only, inside
`phone/ios/scripts/test.sh` (`--dead-code-only` runs just that step), and fails on any finding. A
declaration that is used in a way the index cannot see carries `// periphery:ignore - <reason>`.

## Kotlin

detekt is not used yet: its stable release (1.23.8) is built for Kotlin 2.0, and the app is on Kotlin
2.4. The 2.0 line is still in alpha. The compiler's warnings are errors, ktlint formats, and Android
Lint checks the rest.

## SQL and JSON

The hand-written SQL is three files; one is a `pg_dump` and one holds PL/pgSQL function bodies that
sqlfluff's PostgreSQL grammar cannot parse (`SET ... AS $f$ ... $f$`). Queries are checked where they
run: every statement has a plan test as the application role, and a guard rejects a predicate that
row-level security keeps from an index. JSON files are either generated (the contracts are checked
for drift) or data that other code reads byte for byte, so only the parser runs on them.
