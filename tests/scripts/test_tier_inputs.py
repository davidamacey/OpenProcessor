"""What each tier reads (`scripts/test/tier_inputs.toml`): every tracked file is classified, and nothing unknown is safe."""

from __future__ import annotations

import functools
import re
import subprocess
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts' / 'test'))

import tier_inputs
import tiers


REPO = Path(__file__).resolve().parents[2]
MAP = tier_inputs.load()
TIERS = {t.name: t for t in tiers.load()}
# a folder's top name, by the areas that hold all of it
TOPS = {
    'phone': ('ios', 'android', 'phone-e2e'),
    'frontend': ('web', 'web-e2e', 'web-image'),
    'docs': ('docs',),
    'docs-site': ('docs-site',),
    'engine': ('engine',),
    'src': ('backend',),
    'scripts': ('scripts',),
}


@functools.cache
def every_file() -> tuple[str, ...]:
    listed = subprocess.run(
        ['git', '-C', str(REPO), 'ls-files', '-z'], capture_output=True, text=True, check=True
    ).stdout
    return tuple(p for p in listed.split('\0') if p)


@functools.cache
def tracked(*paths: str) -> tuple[str, ...]:
    """The tracked files at or under the paths; all of them when none is given."""
    if not paths:
        return every_file()
    tops = tuple(f'{p.rstrip("/")}/' for p in paths)
    return tuple(p for p in every_file() if p in paths or p.startswith(tops))


# -- the committed map ----------------------------------------------------------------------------------------------


def test_every_tracked_file_is_in_an_area() -> None:
    unknown = [p for p in tracked() if MAP.area_of(p) is None]
    assert not unknown, f'classify these in scripts/test/tier_inputs.toml: {unknown[:20]}'


def test_every_area_owns_a_tracked_file() -> None:
    """An area nothing matches is a moved folder: its rules would protect nothing."""
    used = {MAP.area_of(p) for p in tracked()}
    assert not {a.name for a in MAP.areas} - used


def test_every_tier_has_a_row_and_every_row_a_tier() -> None:
    assert set(MAP.tiers) == set(TIERS)


def test_no_view_ignores_the_harness_or_the_files_read_across_folders() -> None:
    for name, ignored in MAP.views.items():
        assert not ignored & {'cross-read', 'round-core', 'contracts'}, name


def test_a_tier_reads_its_own_test_paths_and_runner_library() -> None:
    for tier in TIERS.values():
        for path in tier.paths:
            files = tracked(path)
            assert files, (tier.name, path)
            assert any(MAP.reads(tier.name, f) for f in files), (tier.name, path)
    for tier, library in {
        'py-db': 'round_host.sh',
        'fe-e2e': 'round_host.sh',
        'py-live': 'round_stacks.sh',
        'rust-gpu-device': 'round_stacks.sh',
        'acceptance': 'round_install.sh',
        'fe-live': 'round_install.sh',
        'ios-unit-ui': 'round_mac.sh',
        'rust-s3': 'round_host.sh',
    }.items():
        assert MAP.reads(tier, f'scripts/test/lib/{library}'), (tier, library)


@functools.cache
def text_of(rel: str) -> str:
    return (REPO / rel).read_text(encoding='utf-8')


def _python_readers(tier: tiers.Tier) -> list[str]:
    files = [p for p in tracked(*tier.paths) if p.endswith('.py') and MAP.reads(tier.name, p)]
    if 'tests/' not in tier.paths:
        return files
    marks = [m for m in re.findall(r'\w+', tier.select) if m not in {'and', 'or', 'not'}]
    marked = re.compile(rf'\bmark\.(?:{"|".join(marks)})\b')
    return [p for p in files if marked.search(text_of(p))]


@pytest.mark.parametrize(
    'name', [t.name for t in TIERS.values() if t.kind == 'pytest' and MAP.ignored(t.name)]
)
def test_no_test_file_of_a_tier_names_a_folder_the_tier_ignores(name: str) -> None:
    """`REPO / 'frontend' / ...` in a test means the tier reads that folder."""
    ignored = [top for top, areas in TOPS.items() if set(areas) <= MAP.ignored(name)]
    assert ignored
    joined = re.compile(rf"/ '({'|'.join(map(re.escape, ignored))})(?:/[\w./-]*)?'")
    found = []
    for rel in _python_readers(TIERS[name]):
        for hit in joined.finditer(text_of(rel)):
            files = tracked(hit.group(0)[3:-1].rstrip('/'))
            if not files or not all(MAP.reads(name, f) for f in files):
                found.append(f'{rel}: {hit.group(0)}')
    assert not found


def test_the_rust_tests_read_no_folder_the_rust_tiers_ignore() -> None:
    """`../../../<path>` out of a crate is a repository path when it exists there."""
    out = re.compile(r'(?:\.\./){2,}([\w-]+/[\w./-]+)')
    joined = re.compile(r'join\("((?:src|docs|scripts|tests|frontend|phone|docs-site)/[\w./-]+)"\)')
    found = set()
    for rel in tracked('engine'):
        if not rel.endswith(('.rs', '.toml')):
            continue
        text = (REPO / rel).read_text(encoding='utf-8')
        crate = REPO / Path(*Path(rel).parts[:3])
        for path in out.findall(text) + joined.findall(text):
            if (crate / path).exists() or not (REPO / path).exists():
                continue
            files = tracked(path)
            if files and not all(MAP.reads('rust-host', f) for f in files):
                found.add(f'{rel}: {path}')
    assert not found


def test_the_mac_tiers_read_all_that_is_shipped_to_the_mac_but_the_other_phone() -> None:
    script = (REPO / 'scripts/dev/mac_build.sh').read_text(encoding='utf-8')
    shipped = re.search(r'^SHIP_PATHS=\((.*)\)$', script, re.M)
    assert shipped is not None
    for tier, other in {'ios-unit-ui': 'phone/android/', 'android-screens': 'phone/ios/'}.items():
        missed = [
            p
            for p in tracked(*shipped.group(1).split())
            if not MAP.reads(tier, p) and not p.startswith((other, 'phone/e2e/'))
        ]
        assert not missed


# -- the rules on a small map ----------------------------------------------------------------------------------------

SMALL = """
[areas]
special = ["web/shared.json"]
web = ["web/", "*.svelte"]
api = ["api/"]
[views.api]
ignores = ["web"]
[tiers]
unit = { view = "api" }
all = {}
"""


@pytest.fixture
def small(tmp_path: Path) -> tier_inputs.InputMap:
    file = tmp_path / 'inputs.toml'
    file.write_text(SMALL)
    return tier_inputs.load(file)


def test_an_ignored_area_does_not_reach_a_tier_and_a_named_exception_does(
    small: tier_inputs.InputMap,
) -> None:
    assert not small.reads('unit', 'web/a.ts')
    assert small.reads('unit', 'api/a.py')
    assert small.reads('unit', 'web/shared.json')
    assert small.reads('all', 'web/a.ts')


def test_an_unknown_path_and_an_unknown_tier_read_everything(small: tier_inputs.InputMap) -> None:
    assert small.area_of('new_folder/x.py') is None
    assert small.reads('unit', 'new_folder/x.py')
    assert small.reads('no-row', 'web/a.ts')
    assert small.never('no-row')


@pytest.mark.parametrize(
    ('old', 'new'),
    [
        ('ignores = ["web"]', 'ignores = ["wbe"]'),
        ('view = "api"', 'view = "apy"'),
        ('all = {}', 'all = { nevr = "x" }'),
        ('all = {}', 'all = { never = "" }'),
        ('all = {}', 'all = { max_age_days = 0 }'),
        ('api = ["api/"]', 'api = []'),
    ],
)
def test_a_name_the_map_does_not_know_is_refused(tmp_path: Path, old: str, new: str) -> None:
    file = tmp_path / 'inputs.toml'
    file.write_text(SMALL.replace(old, new))
    with pytest.raises(tier_inputs.InputsError):
        tier_inputs.load(file)
