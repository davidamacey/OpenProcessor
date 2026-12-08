"""Copy the image's model repository seed into the installed model repository.

The installer's preflight runs this inside the API image:

    python /app/export/sync_model_seed.py /opt/openprocessor/model_repo_seed /app/models

Files the install lacks are added. A model directory that carries a ``MODEL_VERSION`` file (one
integer, raised whenever the shipped model code or config changes in a way the old files cannot
serve) is replaced file by file when the seed's version is newer than the installed one; an install
without the file counts as version 0. Built engines and other files the seed does not ship are never
touched. Profile-managed config values (instance count, GPU id) are rewritten right afterwards by
the installer's profile step, so a replaced ``config.pbtxt`` does not keep the seed's defaults.

A shipped ``config.pbtxt`` that a release changed is refreshed like a package manager refreshes a
conffile (dpkg): ``.shipped_config.json`` in the model directory records the hashes of the config
the install last received. Whenever the seed's config differs from that record, the installed one
is replaced if the user did not edit it, and kept, with the new shipped file saved beside it as
``config.pbtxt.dist`` and a notice, if the user did. Values the installer's profile step rewrites
(max batch size, preferred batch sizes, instance count, GPU ids) do not count as edits, and the
instance count and GPU ids of the installed file are carried into the refreshed one (so a release that
lowers a count reaches an install through the installer's profile pass, which runs right after this sync:
``triton_instance_cap`` in ``scripts/lib/config.sh``). An install
that has no record yet is judged by the same rule against the new shipped config. An engine built
for the old served batch is rebuilt by the installer's engine stamps (``scripts/lib/model_stamps.sh``).

A model the product no longer ships (:data:`RETIRED_MODELS`) is removed from the install with its
built files; any other directory the seed does not ship is left alone.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path


VERSION_FILE = 'MODEL_VERSION'
CONFIG_FILE = 'config.pbtxt'
DIST_FILE = 'config.pbtxt.dist'
LEDGER_FILE = '.shipped_config.json'
#: Lines the installer's profile step and engine cap rewrite (scripts/lib/config.sh, trt_settings.sh);
#: they are not the user's edits. Comment lines start with "#" and never match.
_PROFILE_LINE = re.compile(r'^\s*(max_batch_size|preferred_batch_size|count|gpus)\s*:')
_PLACEMENT_LINE = re.compile(r'^\s*(count|gpus)\s*:')
#: Models a release removed: gpu_image_prep (0.6.0's GPU decode, replaced in 0.7.0 by the frame
#: engine service, engine/crates/frame_engine/).
RETIRED_MODELS = ('gpu_image_prep',)


def _version(model_dir: Path) -> int:
    try:
        return int((model_dir / VERSION_FILE).read_text().strip())
    except (OSError, ValueError):
        return 0


@dataclass
class SyncReport:
    """What a sync did: models replaced by a newer MODEL_VERSION, configs refreshed, configs kept."""

    updated: list[str] = field(default_factory=list)
    refreshed: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _without_profile_values(text: str) -> str:
    lines = (ln.rstrip() for ln in text.splitlines() if not _PROFILE_LINE.match(ln))
    return '\n'.join(ln for ln in lines if ln)


def _carry_placement(shipped: str, installed: str) -> str:
    """The shipped config with the installed instance count and GPU ids (when both have the same lines)."""
    old = [ln for ln in installed.splitlines() if _PLACEMENT_LINE.match(ln)]
    new_lines = shipped.splitlines(keepends=True)
    slots = [i for i, ln in enumerate(new_lines) if _PLACEMENT_LINE.match(ln)]
    if len(old) != len(slots):
        return shipped
    for slot, line in zip(slots, old, strict=True):
        new_lines[slot] = line + ('\n' if new_lines[slot].endswith('\n') else '')
    return ''.join(new_lines)


def _read_ledger(model_dir: Path) -> dict[str, str]:
    try:
        data = json.loads((model_dir / LEDGER_FILE).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_ledger(model_dir: Path, shipped: str) -> None:
    ledger = {
        'shipped_sha256': _sha(shipped),
        'edit_free_sha256': _sha(_without_profile_values(shipped)),
    }
    (model_dir / LEDGER_FILE).write_text(json.dumps(ledger, sort_keys=True) + '\n')


def _refresh_config(seed_model: Path, target: Path, report: SyncReport) -> None:
    """Replace an unedited installed config the release changed; keep an edited one with a notice."""
    shipped = (seed_model / CONFIG_FILE).read_text()
    installed_path = target / CONFIG_FILE
    ledger = _read_ledger(target)
    if ledger.get('shipped_sha256') == _sha(shipped):
        return
    installed = installed_path.read_text()
    # Without a record the file is judged against what is shipped now: only values the profile step
    # rewrites may differ.
    reference = ledger.get('edit_free_sha256') or _sha(_without_profile_values(shipped))
    if _sha(_without_profile_values(installed)) == reference:
        installed_path.write_text(_carry_placement(shipped, installed))
        report.refreshed.append(target.name)
    elif installed != shipped:
        (target / DIST_FILE).write_text(shipped)
        report.kept.append(target.name)


def _copy_tree(src: Path, dst: Path, *, overwrite: bool) -> None:
    for path in sorted(src.rglob('*')):
        target = dst / path.relative_to(src)
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif overwrite or not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def remove_retired(dest: Path) -> list[str]:
    """Delete the retired models' directories from dest and return their names."""
    removed = []
    for name in RETIRED_MODELS:
        target = dest / name
        if target.is_dir():
            shutil.rmtree(target)
            removed.append(name)
    return removed


def sync(seed: Path, dest: Path) -> SyncReport:
    """Merge the seed into dest and report the models replaced, refreshed and kept."""
    dest.mkdir(parents=True, exist_ok=True)
    report = SyncReport()
    for model in sorted(p for p in seed.iterdir() if p.is_dir()):
        target = dest / model.name
        replace = (model / VERSION_FILE).is_file() and _version(model) > _version(target)
        had_config = (target / CONFIG_FILE).is_file()
        _copy_tree(model, target, overwrite=replace)
        if replace:
            report.updated.append(model.name)
        elif had_config and (model / CONFIG_FILE).is_file():
            _refresh_config(model, target, report)
        if (model / CONFIG_FILE).is_file():
            _write_ledger(target, (model / CONFIG_FILE).read_text())
    for path in sorted(p for p in seed.iterdir() if p.is_file()):
        if not (dest / path.name).exists():
            shutil.copy2(path, dest / path.name)
    return report


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print('usage: sync_model_seed.py SEED_DIR MODELS_DIR', file=sys.stderr)
        return 2
    report = sync(Path(argv[1]), Path(argv[2]))
    if report.updated:
        print(f'updated model files: {", ".join(report.updated)}')
    if report.refreshed:
        print(f'refreshed model configs: {", ".join(report.refreshed)}')
    if report.kept:
        print(
            f'kept your edited model configs: {", ".join(report.kept)}; this release ships a changed '
            f'{CONFIG_FILE} for them, saved as {DIST_FILE} beside each (merge it by hand, then delete it)'
        )
    removed = remove_retired(Path(argv[2]))
    if removed:
        print(f'removed retired models: {", ".join(removed)}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
