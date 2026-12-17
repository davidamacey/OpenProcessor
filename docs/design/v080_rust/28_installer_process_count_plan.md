# Plan 28: fewer processes in the installer (bash built-ins in its loops)

Status: **built: I1 and I2 merged on `int/v080`; the budget follow-up is in the release round.** Written 16 Dec 2026 by lane `v8-plan-installer-procs` against
`int/v080` at `8241fb412a`. No product code and no test was changed by this lane. Two fix lanes are carded in
section 5 (I1, I2); both start in wave 3 after plan 25's installer cards E4b and E4a have merged, and before
Q8b (section 6). Master plan and waves: [21_release_finish_plan.md](21_release_finish_plan.md). The finding this
plan answers: plan 27, O1 and OQ-4 ([27_test_suite_efficiency_plan.md](27_test_suite_efficiency_plan.md)). The
installer chain it joins: [25_env_minimal_plan.md](25_env_minimal_plan.md), cards E4b and E4a.

Marks: **[M]** measured by this lane on 16 Dec 2026 (host load average 70 to 100: counts are exact, times are
high); **[E]** read in the code at `8241fb412a`; **[P]** this plan's design; **[U]** unknown until the lane
measures it.

## 1. The user's job, what was asked, the target

An existing detector finds the objects; the user labels them in their own classes, cluster by cluster, and trains
a model. Before any of that the user runs `setup-openprocessor.sh`, once to install and again for every upgrade.
The installer tests run that same script about 430 times per offline pass (plan 27, O1), so every process the
script starts is paid once per real install and hundreds of times per test pass.

The owner asked (16 Dec) to replace the external commands the installer starts inside its loops (`dirname`,
`awk`, `cut`, `tr`, `chmod` after `mktemp`, and similar) by bash built-ins where a built-in does the same job,
to industry standards, with identical behaviour. The scope is what was measured below: no rewrite of a function
that is not on the list, no new feature, no change of what the installer writes.

**Target [P]:** the representative install of section 2 starts at most **1,400** processes (today 3,005 [M]),
counted by the budget test of card I1 after E4a has merged (the count is re-measured then, section 6).

## 2. Baseline

### 2.1 How it was measured [M]

One run of the installer the way `tests/installer/installer_harness.py` runs it for
`test_install_performs_every_step_in_order` (`tests/installer/test_lifecycle.py`): a fake release built by
`build_fake_release`, a `Shimmed` host (the `docker`, `curl`, `nvidia-smi` and other shims of
`tests/installer/shims/`), `install(shimmed)` arguments (`--unattended --dir inst --project opinst-test --version
v9.9.9 --tiers core`, a full install that also starts the shimmed stack). The fixture build was left out of the
count: a small driver built the release and the host, then ran only the installer under
`strace -f -qq -e trace=execve -e signal=none`. Successful `execve` calls were counted (an `unfinished` call is
counted when its `resumed` line returns 0; three `ENOENT` path probes are not processes). Each `#!/bin/bash` shim is
one `execve`.

To map counts to code, the same run was repeated on a `git archive` copy of the tree in which `main`'s
`{ set +x; }` and `unset BASH_XTRACEFD` were disabled (the installer turns tracing off on purpose, the Hugging Face
token passes through it; the test host has no token), with
`PS4='+${BASH_SOURCE[0]##*/}:${LINENO}:${FUNCNAME[0]:-main}: '`. Tracing shows the main installer process only;
child scripts it runs (`./openprocessor ...`, the shims) are counted by `strace` and attributed by their argv.

### 2.2 Totals [M]

| What | Value |
|---|---|
| Successful `execve` of one install | **3,005** (plan 27 counted 3,959 on the older tree of 15 Dec; the tree changed since) |
| Wall time of the same install, no tracing | 21.8 s at load 71; 38.6 s at load about 100 (plan 27: 10.4 to 12.2 s on a quieter host) |
| Cost of one call, loop of 100 (load about 100) | `$(dirname p)` 5.3 ms, `${p%/*}` 0.012 ms; `$(… \| tr '[:upper:]' '[:lower:]')` 10.5 ms, `${v,,}` 0.010 ms; `awk` lookup of one key in the 1,867-line `.env` 5.1 ms |
| Same `.env` lookup as a bash `while read` loop | **74.5 ms** (a `mapfile` loop 52.3 ms): on a large file a bash loop is 10 to 15 times slower than one `awk` (section 3, H4/H6) |

### 2.3 Top 15 commands of one install [M]

| Command | Count | Command | Count | Command | Count |
|---|---|---|---|---|---|
| `awk` | 693 | `cut` | 183 | `docker` (shim) | 50 |
| `chmod` | 355 | `sha256sum` | 177 | `sed` | 46 |
| `dirname` | 347 | `cp` | 177 | `grep` | 43 |
| `mv` | 318 | `mktemp` | 144 | `cat` | 29 |
| `mkdir` | 213 | `tr` | 115 | `env` | 22 |

### 2.4 Where they come from [M]

Main installer process, from the trace (function and line at `8241fb412a`):

| Function (file:line) | Commands per call | Calls | Processes |
|---|---|---|---|
| `install_staged` (`setup-openprocessor.sh:959-966`) and `_place_file` (`:702`), per release file | `dirname`, `mkdir -p`, `cp -p`, `mv -f`, `chmod 644/755` | 176 | 880 |
| `verify_against_sums` via `_sums_lookup` (`:337`) and `_sha256` (`:332`), per tarball file in `fetch_release_artifacts` (`:624-628`) | `awk`, `sha256sum`, `cut` | 177 | 531 |
| `_env_write` (`:1690-1709`), per `.env` or `.install/managed.env` write (`env_set` writes both) | `dirname`, `mktemp`, `chmod 600`, `mv -f` | 126 | 504 |
| `read_env_var` (`:1724`) | `awk` | 162 | 162 |
| `plan_get` (`:1675`) | `printf … \| awk` | 43 | 43 |
| `compose_env_value` (`scripts/lib/compose_files.sh:36`) | `awk` | 43 | 43 |
| `lock_value` (`:2736`) | `awk` | 21 | 21 |
| `compose_layout`, `compose_library_preload`, `compose_library_text_model`, `compose_file_args` (`compose_files.sh:155,98,82,373`) | `tr '[:upper:]' '[:lower:]'` | 31 | 31 |
| `_ms_record` (`scripts/lib/model_setup.sh:361-367`) | `mktemp`, `awk`, `chmod 600`, `mv` | 9 | 35 |
| `state_write` (`:3002-3032`) | `mktemp`, `chmod 600`, `date`, `mv` | 5 | 20 |

Across all processes (`strace` argv), the shared helpers that child scripts also run:

| Helper | Count | Note |
|---|---|---|
| `compose_env_value` `awk` | 170 | about 7 keys per `compose_file_args` call (`OP_BACKUP_NAS_DIR`, `OP_DB_POOLER`, `OP_DATA_DIR`, `OP_QUARANTINE_OVERLAY`, `OP_MODEL_PRELOAD`, `OP_MODEL_ON_DEMAND`, `OP_IMAGE_TAG`); `compose_file_args` ran 23 times |
| `tr '[:upper:]' '[:lower:]'` | 90 | the `case "$(compose_setting … \| tr …)"` lines of `compose_files.sh` and `cli_quarantine.sh:14` |
| `read_env_var`'s `awk` program | 263 | `.env` 181, `.install/managed.env` 51, `env.template` 31; the same program is also `env_get_key` (`scripts/lib/env_generator.sh:16`) |
| `dirname` other than the two rows above | about 42 | `source "$(dirname "${BASH_SOURCE[0]}")/…"` in `scripts/lib/*.sh` (each `./openprocessor` child sources them again), `config.sh:13,29` |

These rows hold about 2,300 of the 3,005 processes. The rest are single calls or real work (`docker`, `curl`,
`tar`, `cp`/`mv` of files, `head -c` of `/dev/urandom` for secrets) and are not in scope.

## 3. Hot spots and their built-in replacements

The pages relied on (read 16 Dec 2026; the host runs bash 5.2.21 and GNU coreutils 9.4, and the local `man bash`
was checked for each point):

- Bash manual, "Shell Parameter Expansion" (<https://www.gnu.org/software/bash/manual/html_node/Shell-Parameter-Expansion.html>):
  `${parameter%word}` removes "the shortest matching pattern" from the end, `${parameter#word}` / `##` from the
  start; `${parameter//pattern/string}` replaces all matches; `${parameter,,}` converts upper case to lower case.
- Bash manual, "Conditional Constructs" (<https://www.gnu.org/software/bash/manual/html_node/Conditional-Constructs.html>):
  `[[ string =~ regexp ]]` is a POSIX extended regular expression; `BASH_REMATCH[0]` is the whole match, `[n]` the
  n-th group; a malformed regexp returns 2.
- Bash manual, "Bash Builtin Commands" (<https://www.gnu.org/software/bash/manual/html_node/Bash-Builtins.html>):
  `printf -v var` "assigns the output to the variable var rather than printing it"; `mapfile -t` removes the
  trailing newline, `readarray` is a synonym; `read -r`: "backslash does not act as an escape character"; with
  more words than names "the remaining words … are assigned to the last name"; `printf '%(fmt)T'` with `-1` is the
  current time.
- Bash manual, "Command Substitution" (local `man bash` 5.2.21; the web page answered 429 that day): it runs "in a
  subshell environment" (a fork, but no `execve`); "`$(cat file)` can be replaced by the equivalent but faster
  `$(< file)`".
- GNU coreutils, "mktemp invocation" (`info coreutils 'mktemp invocation'`): a created file has "read and write
  permissions for the current user, but no permissions for the group or others; these permissions are reduced if
  the current umask is more restrictive". So `chmod 600` right after `mktemp` changes nothing [E: the installer's
  `main` sets `umask 022`, which is less restrictive].
- GNU coreutils `sha256sum`: a file name with a backslash or a newline is printed escaped, the line then starts
  with `\` [M: `sha256sum -- 'a\b'` printed `\e3b0…  a\\b` on this host]; `-z/--zero` (no escaping) exists only
  from coreutils 9.0, so the installer cannot rely on it on older hosts.
- ShellCheck SC2001 (<https://www.shellcheck.net/wiki/SC2001>): "See if you can use `${variable//search/replace}`
  instead … for simple substitutions, a parameter expansion can do it with less overhead". SC2002
  (<https://www.shellcheck.net/wiki/SC2002>): useless `cat`.
- Not used: bash loadable built-ins (`enable -f … dirname/mkdir/rm`): they need the distribution's optional
  `bash-builtins` files (`/usr/lib/bash` does not exist on this host [M]); the installer must run on a stock host.
  No hand-written `mktemp` either: keeping `mktemp` is the documented safe way to create a unique file.

The repository's shell rules stay: `#!/bin/bash`, `set -Eeuo pipefail` in `main`, quoted expansions, `[[ ]]`,
ShellCheck at warning level and `shfmt` (hooks `shellcheck`, `shfmt` in `.pre-commit-config.yaml`).
The installer already relies on bash 4+ features (associative arrays, `${v,,}` elsewhere) [E], so no new minimum.

Each row: the hot spot, today's command, the replacement, the behaviour that must stay the same and the test
that proves it (section 4). Counts are per install [M]; "after" is [P].

### H1 release verification: one hash run, one sums table (531 → about 2; card I1)

- **Where:** `setup-openprocessor.sh` `_sha256` (`sha256sum "$1" | cut -d' ' -f1`), `_sums_lookup`
  (`awk -v p="$2" '($2 == p || $2 == "*" p) { print $1; exit }'`), `verify_against_sums`, and the per-file loop of
  `fetch_release_artifacts` over the extracted tarball.
- **Replacement [P]:** `_sums_load SUMS` reads the list once with `while read -r hash name _` into an associative
  array; a leading `*` is stripped from `name`, and the first line for a name wins (as `awk … exit` does). For the
  tarball loop, the file list from `find -print0` is kept in order; one `sha256sum --` over all of them, parsed with
  `read -r got name`; then the same loop compares in the same order and stops on the first failure with today's
  message. `_sha256` of a single file (the tarball, the self check, the raw-file fallback, which verifies after each
  download) keeps one `sha256sum` and drops `cut`: `got="$(sha256sum -- "$1")"; got="${got%% *}"`.
- **Guard:** fail closed on any staged path holding a backslash or a newline, and on an output line starting with
  `\` (escaped name); release paths never hold either [E: `release-manifest.txt`]. awk's `$2` is the second
  blank-separated field: a name with a space never matched; `read -r hash name _` gives the same `name`. A sums
  line with leading blanks: both skip them. A missing entry still says `SHA256SUMS has no entry for NAME`; a
  mismatch still says `checksum mismatch for NAME` for the first bad file in `find` order. A file list that
  outgrows `ARG_MAX` (2 MB here; 177 paths are about 30 KB) is refused by the kernel and the run stops, never
  verified in part.

### H2 placing the staged release (880 → about 355; card I1)

- **Where:** `install_staged` (per file: `mkdir -p "${OP_DIR}/$(dirname "$rel")"`, `_place_file` = `cp -p` to
  `.op-new` then `mv -f`, then `chmod 644` or `755`).
- **Replacement [P]:** (a) the directory of `rel` by expansion, with the no-slash case handled:
  `[[ "$rel" == */* ]] && d="${rel%/*}" || d=.` (`dirname a` is `.`, while `${rel%/*}` of `a` is `a`: without the
  guard a top-level file would become a directory and `cp` would fail). (b) Directories collected in an associative
  array during the walk and made by one `mkdir -p --` before the copy loop. (c) Modes set on the staged files
  before copying, one `chmod 755 --` for the `exec`-flagged list and one `chmod 644 --` for the rest; `cp -p`
  carries the mode into `.op-new`, so the placed file has its final mode the moment it is renamed (today there is a
  short window with the staged mode). (d) `cp -p` + `mv -f` stay: the rename is what lets a running script keep its
  old inode (comment at `_place_file`); there is no rename built-in.
- **Guard:** `preserve`-flagged files already present and `.env` are still skipped; the set of files, their
  content, mode, timestamps and the rename behaviour are unchanged; a directory named like a file never appears.
- **Same pattern, not in this run [E]:** `restore_install_files` (`:518-527`, rollback), the backup copy of
  `backup_install` (`:823-829`, upgrade), the empty-directory walk of the dropped-file prune (`:938-941`), and the
  `fetch_release_artifacts` raw-file fallback (`:642,650,668`). The lane counts one upgrade test
  (`tests/installer/test_upgrade_resume.py`, one case) and one rollback test before touching them [U]; they change
  only where that run shows 20 or more processes from the loop, with the same helper as (a) and (b).

### H3 the `.env` writer (504 → 252; card I1)

- **Where:** `_env_write`: `dir="$(dirname "$file")"`, `tmp="$(mktemp "${dir}/.env.XXXXXX")"`, `chmod 600 "$tmp"`,
  `mv -f`.
- **Replacement [P]:** `dir` by the guarded expansion of H2 (`ENV_FILE` is absolute [E], but the helper keeps the
  guard); `chmod 600` removed (mktemp already creates the file 0600, section 3 sources). `mktemp` and `mv -f` stay:
  the temp file must be unique and in the target's directory for an atomic rename.
- **Same change elsewhere [E]:** `state_write` (`:3002-3003`) and `:2974-2975` (I1); `_ms_record`
  (`scripts/lib/model_setup.sh:361-366`), `install_state.sh:17-18`, `env_generator.sh:29` (I2). Only `chmod 600`
  directly after a `mktemp` that created the file goes; every other `chmod` stays.
- **Guard:** the written file is mode 600 and its bytes are identical; a failed write still removes the temp file
  and leaves the target untouched.
- **Not in scope, measured [M]:** `_env_write` copies the file line by line in bash. On the 1,867-line `.env` of
  this run one pass costs about 75 ms at this load, about 63 passes per install (half of the 126 writes go to the
  63-line `managed.env`). Plan 25's E4a makes the written `.env` the short starter template, which shrinks that
  cost; the lane re-measures after E4a instead of changing the loop.

### H4 the installer's own lookups (226 → about 25; card I1)

- **`plan_get` (43 → 0):** `printf '%s\n' "$1" | awk -v k="$2" 'index($0, k "=") == 1 { print substr(…); exit }'`
  becomes a `while IFS= read -r line` loop over `<<< "$1"` (a few dozen lines held in a variable) that prints
  `${line#"$2"=}` for the first line matching `[[ "$line" == "$2="* ]]` and **always returns 0** (awk exits 0 when
  nothing matches; a bare loop would return the last `[[ ]]`'s 1 and stop the run under `set -e`).
- **`lock_value` (21 → 0):** `awk -F= -v k="$2" '$1 == k { print substr($0, length(k) + 2); exit }' "$1"` over
  `images.lock` becomes the same loop over the file with `[[ "${line%%=*}" == "$2" ]]`. A line without `=`: awk's
  `$1` is the whole line and so is `${line%%=*}`; both print the rest after `length(k)+1` characters. The lane
  checks the file is small (it is a list of image references [E]) before choosing the loop [U].
- **`read_env_var` (162 in the main process):** stays `awk` for `.env` and `managed.env`: on a large `.env` a bash
  loop is 10 to 15 times slower [M], and an upgrade reads the large 0.7.0 `.env`. Only the `env.template` reads of
  `env_set_default` (31 [M]) are cached: the template is a release file that does not change after
  `install_staged`; one `awk` prints every `KEY=VALUE` pair (last one wins, the program's rule) into an associative
  array the first time it is needed. The cache is keyed by path and dropped by `install_staged`.
- **Guard:** an empty value, a missing key, a value holding `=`, a key that is a prefix of another (`API_PORT` and
  `API_PORT_X`), a last line with no newline, CRLF lines (both keep the `\r`), repeated keys (last wins for the
  env reader, first wins for `plan_get` and `lock_value`, as today).

### H5 compose settings read per `compose_file_args` (260 → about 25; card I2)

- **Where:** `compose_setting` → `compose_env_value` (`scripts/lib/compose_files.sh:34-37,145-149`) is called about
  7 times by every `compose_file_args`, each one `awk` over `.env`; the `case "$(compose_setting … | tr
  '[:upper:]' '[:lower:]')"` lines (`compose_files.sh:46,82,98,123,155,157,373`, `cli_quarantine.sh:14`) add a
  pipeline each.
- **Replacement [P]:** (a) `tr` → `${value,,}` after `compose_setting` into a local. (b) One `awk` per
  `compose_file_args` call reads every key the call needs (`KEY=VALUE` lines, last wins) into an associative array
  that `compose_setting` consults while that call runs, and that is cleared when it returns, so a value changed
  between two calls (the installer writes `.env` between `dc` calls) is always read afresh. A shell variable still
  wins over `.env`, as `compose_setting` does today. (c) The multi-key reader is written once, beside `env_get_key`
  in `scripts/lib/env_generator.sh`, not as a fourth copy of the `.env` reader (today the same program is
  `read_env_var`, `env_get_key` and, without the exit status, `compose_env_value` [E]).
- **Guard:** `tr` in GNU coreutils maps bytes and leaves a non-ASCII letter as it is, `${v,,}` lowers it by locale:
  every compared word is ASCII (`pe`, `mobileclip`, `home`, `scale`, `on`, `true`, …), so a non-ASCII value falls to
  the same default or refusal branch either way; the test pins that. The set of `-f` files `compose_file_args`
  returns is identical for every layout, footprint and overlay setting (`tests/installer/test_compose_file_list.py`
  already covers the list; it must stay green unchanged).

### H6 library directory on `source` (about 42 → 0; card I2)

- **Where:** `source "$(dirname "${BASH_SOURCE[0]}")/x.sh"` in `scripts/lib/{setup_access,setup_prereq,host_sizing,
  setup_services,compose_files,bind_dirs,cli_config_set,model_groups}.sh`, `config.sh:13,29`.
- **Replacement [P]:** the guarded expansion of H2 on `${BASH_SOURCE[0]}` (a file sourced by a bare name has no
  slash: `dirname` gives `.`). `config.sh:29`'s three nested `dirname` become one guarded expansion that strips
  three components; its `PROJECT_DIR` must equal today's for a relative and an absolute `BASH_SOURCE`.
- **Guard:** the sourced file is the same for `bash scripts/lib/x.sh`, `source x.sh` from that folder, and an
  absolute path.

### Not in scope (measured, too small or real work)

`docker` (shims, real work), `cp`/`mv` of release files (H2 (d)), `head -c` of `/dev/urandom` and `tr` in
`_cp_random` (6 calls, secrets: no change), `model_setup_redact` `sed` (11, one redaction per log line stream),
`_model_setup_logdir` (11 `mkdir` + 11 `chmod 700`), `state_get` (3), `date` (6): each under 20 per run. Forks of
command substitutions (no `execve`) were not counted [U] and are not a target.

### Savings [P]

| Hot spot | Today [M] | After [P] | Card |
|---|---|---|---|
| H1 verification | 531 | about 2 | I1 |
| H2 placing | 880 | about 355 | I1 |
| H3 writers (`_env_write`, `state_write`; `_ms_record` and the others) | 504 + 10; 12 | 252 + 5; 6 | I1; I2 |
| H4 installer lookups | 226 | about 25 + 162 (`read_env_var` stays) | I1 |
| H5 compose settings | 260 | about 25 | I2 |
| H6 `source` directories | about 42 | 0 | I2 |
| **Whole install** | **3,005** | **about 1,300** (budget 1,400) | |

At the measured cost of about 5 ms per external call on a loaded host, about 1,700 fewer processes are about 8 s
per install at that load [P]; the quiet-host saving is [U] (the lane times one run before and after).

## 4. Tests

**The budget test (card I1, red first).** `tests/installer/test_installer_process_budget.py`: one
`install(shimmed)` after `shimmed.wrap_argv_loggers([...])` (the existing helper of
`tests/installer/installer_harness.py`: a wrapper per tool that logs its argv to `SHIM_LOG` and `exec`s the real
binary) over the tools of section 2.3 except `docker` (already a logging shim); the test counts log lines per tool.
No `strace` (not in CI [E]). Assertions: the total of the wrapped tools is at most the budget, and per tool:
`sha256sum` ≤ 3, `cut` ≤ 10, `dirname` ≤ 5, `tr` ≤ 10, `chmod` ≤ 30, `mkdir` ≤ 20, `awk` ≤ the measured value after
the change plus 10 %. It fails on today's code (3,005 [M]: `sha256sum` 177, `dirname` 347). The budget lives as
named constants with a comment naming this plan; it may only go down (as the repository's ratchet baselines). The
wrappers double the process count of that one test; it stays one test, not a fixture of others.

**Equivalence tests (red first: the helpers do not exist yet).** `tests/installer/test_shell_builtin_helpers.py`,
through `OP_SOURCE_ONLY=1 source setup-openprocessor.sh` (the pattern of
`tests/installer/test_ownership_and_rerun.py`) and `source scripts/lib/…` for I2. The oracle is the old command
itself, run in the same test on the same input, so the test proves equality and not a hand-written expectation:

- directory helper vs `dirname`: `a`, `a/b`, `/a/b`, `/a`, `/`, `a/`, `a//b`, `./a`, `../a/b`, a name with a space,
  a name starting with `-`. Where they must differ (`a/`, `/`, `//`), the test pins that no installer input takes
  that form (release paths are relative file paths without a trailing slash [E]) and that the helper refuses it.
- sums table vs `_sums_lookup`'s `awk`: `hash  name`, `hash *name`, both forms for one name (first wins), a name
  with a space, a missing name, leading blanks, a CRLF line; batched hashes vs per-file `sha256sum` on a staged
  tree; an escaped name is refused.
- `.env` and lock readers vs their `awk` programs: the guard list of H4 and H5, on a 1,867-line `.env` copied from
  the shimmed install and on a short one.
- lower-casing: `${v,,}` vs `tr` on the compared words, an empty value and a non-ASCII value (same branch).
- modes: a placed release file is 644 or 755 and its `.op-new` never exists after `install_staged`; a file written
  by `_env_write` and `state_write` is 600.
- the existing installer tests stay green unchanged, in particular `test_lifecycle.py`,
  `test_prune_dropped_files.py`, `test_ownership_and_rerun.py`, `test_security.py` (checksum refusals),
  `test_compose_file_list.py`, `test_static.py`.

**Light checks per lane:** `shellcheck` and `shfmt` hooks on touched files, the two new test files, the installer
test files named above (the lane's targeted set, not the folder), `bash -n` (`test_static.py`), one timed
installer run before and after (no stack: the shimmed host). The full `tests/installer/` folder runs in the
coordinator's wave sweep.

## 5. Lane cards

### I1 `v8-installer-procs-setup`: built-ins in `setup-openprocessor.sh` (Sonnet, effort high; wave 3, after E4a, and after DS1 when DS1 runs; 4 to 5 h; Opus review before merge: checksum verification and file placement)

- **Owns:** `setup-openprocessor.sh` (`_sha256`, `_sums_lookup`, `verify_against_sums`, the tarball loop of
  `fetch_release_artifacts`, `install_staged`, `_place_file` callers, `_env_write`, `state_write`, `plan_get`,
  `lock_value`, the `env.template` cache of `env_set_default`; H2's same-pattern loops only if the step-1 count
  qualifies), `tests/installer/test_installer_process_budget.py`, `tests/installer/test_shell_builtin_helpers.py`
  (the setup half).
- **Steps:** (1) re-measure section 2 on the merged tree (E4a changes `_env_write`'s callers and the `.env`
  length): the `strace` method of 2.1 and the wrapped-tool count of section 4; write both in the hand-back. (2) The
  budget test and the equivalence tests, red. (3) H1, H2, H3, H4 in that order, one commit each, each turning its
  equivalence tests green. (4) Budget set from the measured count plus 10 %, never above 1,400. (5) `make
  contracts` is not touched (no wire change).
- **Red first:** the budget test fails on the merged tree before step 3 (count above budget); each equivalence test
  fails because its helper is missing.
- **Docs to read and cite in the hand-back:** the pages of section 3; `docs/development/code_standards.md`.
- **Done:** the representative install starts at most 1,400 processes (target about 1,300) with `sha256sum` ≤ 3
  and `dirname` ≤ 5; every existing installer test of the targeted set green unchanged; hooks green on touched
  files; timed run before and after in the hand-back.

### I2 `v8-installer-procs-lib`: built-ins in `scripts/lib/` (Sonnet, effort medium; wave 3, after E4a; in parallel with I1; 2 to 3 h)

- **Owns:** `scripts/lib/compose_files.sh` (H5), `scripts/lib/cli_quarantine.sh:14`, `scripts/lib/env_generator.sh`
  (the multi-key reader beside `env_get_key`; `env_set_key`'s `dirname`), `scripts/lib/model_setup.sh`
  (`_ms_record`'s `chmod`), `scripts/lib/install_state.sh`, the `source` lines of H6 in `scripts/lib/*.sh`,
  `scripts/lib/config.sh:13,29`, the library half of `tests/installer/test_shell_builtin_helpers.py` (I1 creates the
  file; when I2 finishes first it creates it and I1 adds its half; the coordinator resolves the merge by keeping
  both halves).
- **Red first:** equivalence tests for the multi-key reader, `${v,,}` and the library directory; then H5 (a), H5
  (b), H6, H3's library rows, one commit each.
- **Done:** `compose_env_value`'s `awk` runs at most once per `compose_file_args` call and no `tr` runs in the
  compose helpers (counted by I1's budget test when merged; before that by the lane with the wrapped-tool count);
  `test_compose_file_list.py`, `test_cli_compose_files.py`, `test_compose_stop_inactive.py`,
  `test_model_setup.py`, `test_env_generator.py` green unchanged; hooks green on touched files.
- **After both merge:** the coordinator lowers I1's budget to the merged count plus 10 % in the wave commit.

## 6. Order, shared files, open points

**Place in the waves.** Wave 3 of plan 21 (section 5). Plan 25's installer cards own `setup-openprocessor.sh`
first: **E4b, then E4a**, then DS1 when it runs (plan 23 section 4 already gives DS1 the file after E4a). I1 starts
when E4a (and DS1, when it runs) has merged; I2 starts when E4a has merged. Both merge **before Q8b**, which edits
help texts and messages in the same files last. The chain becomes F17b → E4b → E4a → (DS1) → I1 → Q8b: I1 adds
its 4 to 5 hours to the critical path of plan 21 unless the coordinator runs Q8b's docs-only part beside it; that
is the coordinator's call.

**Shared files** (to add to plan 23 section 4 by the coordinator):

| File | Order |
|---|---|
| `setup-openprocessor.sh` | LD1, F17b, E4b, E4a, DS1 and E9b (one line) when they run, **I1**, then Q8b |
| `scripts/lib/compose_files.sh`, `scripts/lib/env_generator.sh`, `scripts/lib/config.sh` | E4a, **I2**, then Q8b |
| `scripts/lib/model_setup.sh`, `scripts/lib/install_state.sh`, `scripts/lib/cli_quarantine.sh`, the `source` lines of `scripts/lib/*.sh` | **I2** (no other wave-3 card owns them [E: plan 23 section 4, plan 25 cards]) |
| `tests/installer/test_shell_builtin_helpers.py` | I1 and I2 (section 5) |

**Open points [U].** (1) The counts after E4a (step 1 of I1): E4a moves the installer's values to
`.install/managed.env` and shortens `.env`, which changes H3 and H4. (2) Whether the upgrade and rollback loops of
H2 qualify (I1 step 1). (3) The quiet-host time saved per install. (4) OQ-4 of plan 27 said "not in 0.8.0 (scope
freeze)"; the owner asked for this plan on 16 Dec, so it is planned for wave 3 as a speed fix with no behaviour
change; if the owner keeps the freeze, the two cards run first after the tag instead, unchanged.
