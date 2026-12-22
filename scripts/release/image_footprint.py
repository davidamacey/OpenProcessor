#!/usr/bin/env python3
"""Exact size footprint of our container images: per image and distinct over a set.

The chapter-S bars are sizes: one per image, and the bytes an install downloads once shared
layers are counted once. `docker history` cannot give them (rows for instructions that add no
layer have size 0, so its rows do not line up with the layer ids), and `docker image inspect`
carries the layer diff ids but no per-layer size.

Method (named in every report): `docker save IMAGE` is read as a tar stream. The image config
in it lists `rootfs.diff_ids` in layer order, `manifest.json` lists the layer files in the same
order, and each layer file's tar-header size is that layer's exact uncompressed size. The config's
`history` (with its `empty_layer` flags) is never needed, so nothing is aligned by position.
A layer is identified by its diff id, so two images that share a prefix share those layers.
The diff id is the digest of the layer's uncompressed tar (OCI image config specification,
https://github.com/opencontainers/image-spec/blob/main/config.md), so the size of a diff id never
changes. An image is therefore saved only for layers no other saved image holds, the saves run side
by side (dockerd writes one save on one core), and with `--layer-cache FILE` a layer measured in an
earlier run is not measured again: an image whose layers are all known needs `docker image inspect` only.
With `--registry HOST:PORT` the compressed (pulled) size of each layer comes from the layer
descriptors of the image's manifest in that registry (OCI image manifest spec; registry HTTP API
v2), matched to the diff ids by position in the config.

Usage:
  image_footprint.py REF [REF ...]                 images by reference (a KEY=REF form names the key)
  image_footprint.py --profile full --profile library-only --namespace op-local --tag-suffix -s-w2-abc

Budgets: --budgets scripts/release/image_budgets.tsv exits 1 and names every image over its bar.

Exit codes: 0 ok, 1 an image is over its budget, 2 misuse or an image could not be measured.
Standard library only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import http.client
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
from pathlib import Path
from typing import IO


EXIT_OVER_BUDGET = 1
EXIT_ERROR = 2
_JSON_BLOB_LIMIT = 1 << 20  # config, manifest and index blobs are far smaller than a layer
_SAVE_JOBS = 6  # `docker save` runs at a time
_CACHE_ROW = re.compile(r'(sha256:[0-9a-f]{64})\t(\d+)\n')


class FootprintError(Exception):
    """An image could not be measured exactly."""


@dataclasses.dataclass
class ImageSize:
    ref: str
    layers: list[tuple[str, int]]
    size: int = 0  # sum over the image's layers, as `docker image ls` counts it
    new: int = 0  # distinct bytes not already in an image listed before this one
    compressed: int | None = None  # pulled bytes of the image, when registry sizes are given
    compressed_new: int | None = None


@dataclasses.dataclass
class Report:
    images: list[ImageSize]
    distinct: int = 0
    compressed_distinct: int | None = None


def read_layers(stream: IO[bytes]) -> list[tuple[str, int]]:
    """[(diff id, uncompressed bytes)] of the first image of a `docker save` stream, bottom first."""
    sizes: dict[str, int] = {}
    blobs: dict[str, bytes] = {}
    with tarfile.open(fileobj=stream, mode='r|') as tar:
        for member in tar:
            if not member.isfile():
                continue
            sizes[member.name] = member.size
            if member.size <= _JSON_BLOB_LIMIT:
                handle = tar.extractfile(member)
                data = handle.read() if handle else b''
                if data.startswith((b'{', b'[')):
                    blobs[member.name] = data
    try:
        entry = json.loads(blobs['manifest.json'])[0]
        diff_ids = json.loads(blobs[entry['Config']])['rootfs']['diff_ids']
        paths = entry['Layers']
    except (KeyError, IndexError, ValueError) as exc:
        raise FootprintError(
            f'not a docker save stream with a manifest and config: {exc!r}'
        ) from exc
    if len(paths) != len(diff_ids):
        raise FootprintError(f'{len(paths)} layer files for {len(diff_ids)} diff ids')
    layers: list[tuple[str, int]] = []
    for path, diff in zip(paths, diff_ids, strict=True):
        blob_hex = path.rsplit('/', 1)[-1]
        if path.startswith('blobs/sha256/') and blob_hex != diff.split(':', 1)[-1]:
            raise FootprintError(
                f'layer {path} is stored compressed (its name is not its diff id): '
                'sizes would not be uncompressed sizes; use the classic image store'
            )
        layers.append((diff, sizes[path]))
    return layers


def _save(ref: str, docker_bin: str, timeout: float) -> list[tuple[str, int]]:
    proc = subprocess.Popen(  # nosec B603  fixed argv list, no shell; docker_bin is the caller's own binary
        [docker_bin, 'save', ref], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert proc.stdout is not None
    timer = threading.Timer(timeout, proc.kill)
    timer.start()
    try:
        layers = read_layers(proc.stdout)
        while proc.stdout.read(1 << 20):  # drain the tar's trailing padding so docker can exit
            pass
    except (tarfile.TarError, EOFError) as exc:
        proc.kill()
        proc.wait()
        err = (proc.stderr.read() if proc.stderr else b'').decode(errors='replace').strip()
        raise FootprintError(f'{ref}: docker save failed: {err or exc}') from exc
    finally:
        timer.cancel()
    if proc.wait() != 0:
        err = (proc.stderr.read() if proc.stderr else b'').decode(errors='replace').strip()
        raise FootprintError(f'{ref}: docker save exited {proc.returncode}: {err}')
    return layers


def _diff_ids(ref: str, docker_bin: str) -> list[str]:
    run = subprocess.run(  # nosec B603  fixed argv list, no shell
        [docker_bin, 'image', 'inspect', '--format', '{{json .RootFS.Layers}}', ref],
        capture_output=True, text=True, check=False, timeout=120,
    )  # fmt: skip
    if run.returncode != 0:
        raise FootprintError(f'{ref}: docker image inspect failed: {run.stderr.strip()}')
    try:
        ids = json.loads(run.stdout)
    except ValueError as exc:
        raise FootprintError(f'{ref}: docker image inspect gave no layer list: {exc}') from exc
    return list(ids or [])


def read_layer_cache(path: Path) -> dict[str, int]:
    """{diff id: uncompressed bytes} of the whole rows; anything else in the file is measured again."""
    if not path.exists():
        return {}
    rows = path.read_text(errors='replace').splitlines(keepends=True)
    return {m[1]: int(m[2]) for m in map(_CACHE_ROW.fullmatch, rows) if m}


def write_layer_cache(path: Path, sizes: dict[str, int]) -> None:
    """Replace the file in one step, so a reader never sees half a row. Two writers at once can lose
    a row, which costs a measurement, never a wrong size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ''.join(f'{d}\t{s}\n' for d, s in sorted({**read_layer_cache(path), **sizes}.items()))
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
        tmp.write(rows)
    Path(tmp.name).replace(path)


def _to_save(diff_ids: dict[str, list[str]], known: dict[str, int]) -> list[str]:
    """The images that must be saved for every layer to be known: one whose unknown layers are all in
    the other images on the list is dropped, the smallest first."""
    missing = {ref: set(ids) - known.keys() for ref, ids in diff_ids.items()}
    chosen = {ref: ids for ref, ids in missing.items() if ids}
    for ref in sorted(chosen, key=lambda r: len(diff_ids[r])):
        others = set().union(*(ids for other, ids in chosen.items() if other != ref))
        if chosen[ref] <= others:
            del chosen[ref]
    return list(chosen)


def layer_sizes(
    refs: list[str], *, docker_bin: str, timeout: float, layer_cache: Path | None
) -> dict[str, list[tuple[str, int]]]:
    """{ref: [(diff id, uncompressed bytes)]}, bottom first."""
    diff_ids = {ref: _diff_ids(ref, docker_bin) for ref in refs}
    known = read_layer_cache(layer_cache) if layer_cache else {}
    learned: dict[str, int] = {}
    with concurrent.futures.ThreadPoolExecutor(_SAVE_JOBS) as pool:
        saves = {pool.submit(_save, r, docker_bin, timeout): r for r in _to_save(diff_ids, known)}
        try:
            for done in concurrent.futures.as_completed(saves):
                layers = done.result()
                if [d for d, _ in layers] != diff_ids[saves[done]]:
                    raise FootprintError(f'{saves[done]}: the image changed while it was measured')
                learned.update(layers)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            if layer_cache and learned:
                write_layer_cache(layer_cache, learned)
    sizes = {**known, **learned}
    return {ref: [(d, sizes[d]) for d in ids] for ref, ids in diff_ids.items()}


def measure(
    refs: list[str],
    *,
    docker_bin: str = 'docker',
    timeout: float = 1800.0,
    compressed: dict[str, int] | None = None,
    layer_cache: Path | None = None,
) -> Report:
    """Measure the images in order; each image's `new` counts only layers not seen before it.

    `compressed` maps a diff id to its pulled size (see registry_sizes); it adds the compressed columns.
    """
    seen: set[str] = set()
    images: list[ImageSize] = []
    distinct = 0
    comp_distinct = 0
    measured = layer_sizes(refs, docker_bin=docker_bin, timeout=timeout, layer_cache=layer_cache)
    for ref in refs:
        layers = measured[ref]
        item = ImageSize(ref=ref, layers=layers, size=sum(s for _, s in layers))
        if compressed is not None:
            item.compressed = sum(compressed.get(d, 0) for d, _ in layers)
            item.compressed_new = 0
        for diff, size in layers:
            if diff not in seen:
                seen.add(diff)
                item.new += size
                if compressed is not None:
                    item.compressed_new = (item.compressed_new or 0) + compressed.get(diff, 0)
        distinct += item.new
        comp_distinct += item.compressed_new or 0
        images.append(item)
    return Report(
        images=images,
        distinct=distinct,
        compressed_distinct=comp_distinct if compressed is not None else None,
    )


def distinct_bytes(
    images: list[ImageSize], compressed: dict[str, int] | None = None
) -> tuple[int, int | None]:
    """Distinct (uncompressed, compressed) bytes over a set of measured images."""
    layers = {d: s for i in images for d, s in i.layers}
    comp = sum(compressed.get(d, 0) for d in layers) if compressed is not None else None
    return sum(layers.values()), comp


# ── install profiles: which images an install pulls ──────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_PROJECT = 's-footprint'  # never the live project name (compose project-name hazard)
# Compose profile sets: `library-only` is the tiers core,cropwright,render plus the one-shot
# export image of profile `setup` (profile-less services are always included).
PROFILES: dict[str, list[str]] = {
    'full': ['*'],
    'library-only': ['cropwright', 'render', 'setup'],
}


def image_names() -> dict[str, str]:
    """{image key: image repo name} from the one image table (scripts/lib/image_keys.sh)."""
    script = (
        f'source "{REPO_ROOT}/scripts/lib/image_keys.sh"; '
        'for k in $(image_keys build); do echo "$k $(image_key_field "$k" image)"; done'
    )
    out = subprocess.run(  # nosec B603 B607  fixed script, no user input
        ['bash', '-c', script], capture_output=True, text=True, check=True, timeout=30
    ).stdout
    return dict(line.split() for line in out.splitlines() if line.strip())


def _name_of(ref: str) -> str:
    return ref.split('@', maxsplit=1)[0].rsplit('/', 1)[-1].split(':', maxsplit=1)[0]


def split_images(compose_output: str, names: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """({key: ref} of our images, [other refs]) from `compose config --images`, each ref once."""
    by_name = {name: key for key, name in names.items()}
    ours: dict[str, str] = {}
    other: list[str] = []
    for ref in dict.fromkeys(compose_output.split()):
        key = by_name.get(_name_of(ref))
        if key is None:
            other.append(ref)
        else:
            ours[key] = ref
    return ours, other


def compose_images(profile: str, *, docker_bin: str, namespace: str | None, tag: str | None) -> str:
    """`docker compose config --images` for a named install profile (reads files, runs nothing)."""
    if profile not in PROFILES:
        raise FootprintError(f'unknown profile {profile!r}; choose from {", ".join(PROFILES)}')
    argv = [docker_bin, 'compose', '-p', COMPOSE_PROJECT, '-f', 'docker-compose.yml']
    for name in PROFILES[profile]:
        argv += ['--profile', name]
    argv += ['config', '--images']
    env = dict(os.environ)
    if namespace:
        env['OP_IMAGE_REPO'] = namespace
    if tag:
        env['OP_IMAGE_TAG'] = tag
    run = subprocess.run(  # nosec B603  fixed argv list, no shell
        argv, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False, timeout=120
    )
    if run.returncode != 0:
        raise FootprintError(f'compose config --images ({profile}) failed: {run.stderr.strip()}')
    return run.stdout


# ── pulled (compressed) sizes from a registry ────────────────────────────────────────────────

_MANIFEST_TYPES = ', '.join(
    (
        'application/vnd.oci.image.index.v1+json',
        'application/vnd.oci.image.manifest.v1+json',
        'application/vnd.docker.distribution.manifest.list.v2+json',
        'application/vnd.docker.distribution.manifest.v2+json',
    )
)


def _repo_and_tag(ref: str) -> tuple[str, str]:
    """The registry path and tag (or digest) of a reference; a leading registry host is dropped."""
    if '@' in ref:
        path, tag = ref.split('@', 1)
    else:
        head, _, last = ref.rpartition('/')
        path, _, tag = last.partition(':')
        path = f'{head}/{path}' if head else path
        tag = tag or 'latest'
    parts = path.split('/')
    if len(parts) > 1 and ('.' in parts[0] or ':' in parts[0] or parts[0] == 'localhost'):
        parts = parts[1:]
    return '/'.join(parts), tag


def _get_json(conn: http.client.HTTPConnection, path: str, ref: str, accept: str = '*/*') -> dict:
    try:
        conn.request('GET', path, headers={'Accept': accept})
        resp = conn.getresponse()
        body = resp.read()
    except (OSError, http.client.HTTPException) as exc:
        raise FootprintError(f'{ref}: registry request {path} failed: {exc}') from exc
    if resp.status != 200:
        raise FootprintError(f'{ref}: registry answered {resp.status} for {path}')
    doc: dict = json.loads(body)
    return doc


def registry_sizes(host: str, ref: str, *, timeout: float) -> dict[str, int]:
    """{diff id: compressed layer size} from the image's manifest in the registry at HOST:PORT.

    Layer descriptors of the manifest carry the compressed `size`; the config blob's
    `rootfs.diff_ids` are in the same order (OCI image manifest and image config specs).
    """
    repo, tag = _repo_and_tag(ref)
    conn = http.client.HTTPConnection(host, timeout=timeout)
    try:
        manifest = _get_json(conn, f'/v2/{repo}/manifests/{tag}', ref, _MANIFEST_TYPES)
        if 'manifests' in manifest:
            entries = manifest['manifests']
            pick = next(
                (
                    m
                    for m in entries
                    if (m.get('platform') or {}).get('os') == 'linux'
                    and (m.get('platform') or {}).get('architecture') == 'amd64'
                ),
                entries[0] if entries else None,
            )
            if pick is None:
                raise FootprintError(f'{ref}: the registry index lists no manifest')
            manifest = _get_json(
                conn, f'/v2/{repo}/manifests/{pick["digest"]}', ref, _MANIFEST_TYPES
            )
        config = _get_json(conn, f'/v2/{repo}/blobs/{manifest["config"]["digest"]}', ref)
    finally:
        conn.close()
    diff_ids = config['rootfs']['diff_ids']
    layers = manifest['layers']
    if len(layers) != len(diff_ids):
        raise FootprintError(f'{ref}: {len(layers)} manifest layers for {len(diff_ids)} diff ids')
    return {d: int(layer['size']) for d, layer in zip(diff_ids, layers, strict=True)}


def _gb(n: int | None) -> str:
    return '-' if n is None else f'{n / 1e9:.2f} GB'


def format_text(report: Report, profiles: dict[str, tuple[int, int | None]] | None = None) -> str:
    with_comp = report.compressed_distinct is not None
    out = io.StringIO()
    head = f'{"image":<64} {"uncompressed":>13} {"new":>10}'
    out.write(head + (f' {"pulled":>10} {"pulled new":>11}\n' if with_comp else '\n'))
    for item in report.images:
        row = f'{item.ref:<64} {_gb(item.size):>13} {_gb(item.new):>10}'
        out.write(
            row
            + (
                f' {_gb(item.compressed):>10} {_gb(item.compressed_new):>11}\n'
                if with_comp
                else '\n'
            )
        )
    out.write(f'{"distinct total":<64} {_gb(report.distinct):>13}')
    out.write(f'{"":>11} {_gb(report.compressed_distinct):>10}\n' if with_comp else '\n')
    for name, (size, comp) in (profiles or {}).items():
        out.write(
            f'profile {name}: distinct {_gb(size)}'
            + (f', pulled {_gb(comp)}' if comp is not None else '')
            + '\n'
        )
    return out.getvalue()


def to_json(report: Report, profiles: dict[str, tuple[int, int | None]] | None = None) -> dict:
    return {
        'method': 'docker save: tar-header size of each layer file, matched to rootfs.diff_ids',
        'distinct_bytes': report.distinct,
        'compressed_distinct_bytes': report.compressed_distinct,
        'images': [
            {
                'ref': i.ref,
                'size': i.size,
                'new': i.new,
                'compressed': i.compressed,
                'compressed_new': i.compressed_new,
                'layers': len(i.layers),
            }
            for i in report.images
        ],
        'profiles': {
            n: {'distinct_bytes': s, 'compressed_bytes': c}
            for n, (s, c) in (profiles or {}).items()
        },
    }


# ── size budgets ─────────────────────────────────────────────────────────────────────────────


def load_budgets(path: Path) -> dict[str, tuple[str | None, int]]:
    """{key: (parent key or None, max bytes)} from a tab-separated budgets file."""
    budgets: dict[str, tuple[str | None, int]] = {}
    for n, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        cols = line.split('\t')
        if len(cols) != 3 or not cols[2].isdigit() or int(cols[2]) <= 0:
            raise FootprintError(
                f'{path}:{n}: want "key<TAB>parent or -<TAB>max_bytes", got {raw!r}'
            )
        key, parent, limit = cols
        if key in budgets:
            raise FootprintError(f'{path}:{n}: {key} appears twice')
        budgets[key] = (None if parent == '-' else parent, int(limit))
    return budgets


def check_budgets(
    report: Report, keys: dict[str, str], budgets: dict[str, tuple[str | None, int]]
) -> list[str]:
    """One message per image over its bar or without a budget row; [] when all pass.

    `keys` maps a measured ref to its image key. An unmeasured parent cannot be compared with: error.
    """
    by_key = {keys[i.ref]: i for i in report.images}
    breaches: list[str] = []
    for item in report.images:
        key = keys[item.ref]
        if key not in budgets:
            breaches.append(f'{key} ({item.ref}): no budget row in the budgets file')
            continue
        parent, limit = budgets[key]
        if parent is None:
            used, what = item.size, 'bytes'
        else:
            if parent not in by_key:
                raise FootprintError(
                    f'{key}: its budget parent {parent} was not measured; list it too'
                )
            held = {d for d, _ in by_key[parent].layers}
            used = sum(s for d, s in dict(item.layers).items() if d not in held)
            what = f'bytes over {parent}'
        if used > limit:
            breaches.append(
                f'{key} ({item.ref}): {used} {what}, budget {limit} (over by {used - limit})'
            )
    return breaches


def _version() -> str:
    return (REPO_ROOT / 'VERSION').read_text().strip().removeprefix('v')


def _collect(args: argparse.Namespace) -> tuple[list[str], dict[str, list[str]], dict[str, str]]:
    """(refs to measure in order, {profile: its refs}, {ref: key})."""
    names = image_names()
    keys: dict[str, str] = {}  # ref -> key
    for item in args.refs:
        key, sep, ref = item.partition('=')
        if sep:
            keys[ref] = key
        else:
            keys[item] = next((k for k, n in names.items() if n == _name_of(item)), item)
    members: dict[str, list[str]] = {}
    tag = _version() + args.tag_suffix
    for profile in args.profile:
        text = compose_images(
            profile, docker_bin=args.docker_bin, namespace=args.namespace, tag=tag
        )
        ours, other = split_images(text, names)
        members[profile] = list(ours.values())
        keys.update({ref: key for key, ref in ours.items()})
        if other:
            print(
                f'profile {profile}: not measured (third-party): {", ".join(other)}',
                file=sys.stderr,
            )
    return list(keys), members, keys


def _glue_suffix(argv: list[str]) -> list[str]:
    """`--tag-suffix -s-w2-abc` (as build_and_publish.sh takes it) would read the value as an option."""
    it = iter(argv)
    return [f'{tok}={next(it, "")}' if tok == '--tag-suffix' else tok for tok in it]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('refs', nargs='*', help='image references, or KEY=REF to name the image key')
    ap.add_argument(
        '--profile',
        action='append',
        default=[],
        choices=sorted(PROFILES),
        help='an install profile whose images are measured and totalled (repeatable)',
    )
    ap.add_argument(
        '--namespace', help='image namespace for --profile (sets OP_IMAGE_REPO for compose)'
    )
    ap.add_argument(
        '--tag-suffix',
        default='',
        help='suffix appended to the VERSION file for --profile image tags',
    )
    ap.add_argument(
        '--registry',
        metavar='HOST:PORT',
        help='read pulled (compressed) sizes from the manifests in this registry; refs must exist there under the same path and tag',
    )
    ap.add_argument('--docker-bin', default='docker', help='docker executable (default: docker)')
    ap.add_argument(
        '--timeout',
        type=float,
        default=1800.0,
        help='seconds allowed per `docker save` and per registry request (default 1800)',
    )
    ap.add_argument(
        '--budgets',
        type=Path,
        metavar='FILE',
        help='size budgets (key, parent, max bytes); exit 1 on any image over its bar',
    )
    ap.add_argument(
        '--layer-cache',
        type=Path,
        metavar='FILE',
        help='keep the size of every measured layer here (diff id, bytes) and do not measure it again',
    )
    ap.add_argument('--json', action='store_true', help='print JSON instead of the text table')
    args = ap.parse_args(_glue_suffix(sys.argv[1:] if argv is None else argv))
    try:
        refs, members, keys = _collect(args)
        if not refs:
            ap.error('give image references or --profile')
        compressed: dict[str, int] | None = None
        if args.registry:
            compressed = {}
            for ref in refs:
                compressed.update(
                    registry_sizes(args.registry, ref, timeout=min(args.timeout, 120.0))
                )
        report = measure(
            refs,
            docker_bin=args.docker_bin,
            timeout=args.timeout,
            compressed=compressed,
            layer_cache=args.layer_cache,
        )
        breaches = check_budgets(report, keys, load_budgets(args.budgets)) if args.budgets else []
    except FootprintError as exc:
        print(f'image_footprint: {exc}', file=sys.stderr)
        return EXIT_ERROR
    by_ref = {i.ref: i for i in report.images}
    profiles = {
        name: distinct_bytes([by_ref[r] for r in rs], compressed) for name, rs in members.items()
    }
    print(
        json.dumps(to_json(report, profiles), indent=2)
        if args.json
        else format_text(report, profiles),
        end='\n' if args.json else '',
    )
    for line in breaches:
        print(f'image_footprint: OVER BUDGET {line}', file=sys.stderr)
    return EXIT_OVER_BUDGET if breaches else 0


if __name__ == '__main__':
    sys.exit(main())
