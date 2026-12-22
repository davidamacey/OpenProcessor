"""The command blocks a README reader follows must work against this repo's real compose files,
scripts and env. The README is the front door and links on: the sample walkthrough is the quick
start of the docs site, the wheel example is its guide, and the Docker-only test path is in
CONTRIBUTING.md.

Two concrete breakages are pinned here:

1. **Sample walker 200/200 failed.** ``make sample-coco-readme`` writes to
   ``data/samples/coco_va_readme/``, but the compose mount for ingest is
   ``${OP_SOURCE_ROOT_HOST:-./data/source}:/data/source``. A walker folder outside that mount makes
   every image 404 ``unservable_path``, so the walkthrough must set
   ``OP_SOURCE_ROOT_HOST=./data/samples`` and pass a ``--folder`` under ``/data/source/...``.
2. **The "Docker-only" pytest path does not exist.** The production ``api`` image installs only
   ``requirements.txt`` (no pytest), so CONTRIBUTING must install ``requirements-test.txt`` into the
   running container first.

Also: a stock detector's *entire* label space (all 80 COCO classes) becomes item proposals, which
the walkthrough must warn about before a reader runs the walker unnarrowed.
"""

from __future__ import annotations

from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
README = (REPO_ROOT / 'README.md').read_text()
CONTRIBUTING = (REPO_ROOT / 'CONTRIBUTING.md').read_text()
_DOCS = REPO_ROOT / 'docs-site' / 'docs'
QUICK_START = (_DOCS / 'getting-started' / 'quick-start.mdx').read_text()
WHEEL_GUIDE = (_DOCS / 'guides' / 'wheel-example.mdx').read_text()
# The quick start's curation walkthrough with the public sample.
WALKTHROUGH = QUICK_START[QUICK_START.index('## 2. Curation with public sample data') :]


def _compose_source_root_mount() -> str:
    with (REPO_ROOT / 'docker-compose.yml').open() as fh:
        compose = yaml.safe_load(fh)
    volumes = compose['services']['api-py']['volumes']
    match = next(v for v in volumes if 'OP_SOURCE_ROOT_HOST' in str(v))
    return str(match)


def test_source_root_host_default_and_target_are_what_the_doc_assumes() -> None:
    """Sanity check on the assumption the README tests below rely on."""
    mount = _compose_source_root_mount()
    assert './data/source' in mount
    assert ':/data/source' in mount


def test_the_readme_links_to_the_walkthrough_and_the_wheel_guide() -> None:
    assert '(docs-site/docs/getting-started/quick-start.mdx)' in README
    assert '(docs-site/docs/guides/wheel-example.mdx)' in README


def test_readme_sample_walker_sets_op_source_root_host() -> None:
    assert 'OP_SOURCE_ROOT_HOST=./data/samples' in WALKTHROUGH, (
        "the quick start's sample-walker instructions must point OP_SOURCE_ROOT_HOST at data/samples "
        '(the compose mount target is fixed at /data/source, which data/samples/coco_va_readme is NOT '
        'under by default)'
    )


def test_readme_sample_walker_root_is_under_the_source_mount() -> None:
    assert 'SRC=/data/source/coco_va_readme/images' in WALKTHROUGH, (
        "the quick start's source-checkout folder for bulk_ingest.py must be a container path under "
        '/data/source (the real mount target), not a host-relative or /app/data/samples path'
    )
    assert '--folder $SRC' in WALKTHROUGH
    # The old, broken form must be gone.
    assert '--folder data/samples/coco_va_readme/images' not in WALKTHROUGH


def test_readme_mentions_narrowing_with_the_ingest_policy() -> None:
    assert '/ingest/policy' in WALKTHROUGH, (
        "the quick start's sample-walker instructions must mention the per-project ingest policy -- "
        'otherwise a stock detector proposes items for its entire label space (all 80 COCO classes) '
        'with no pointer to narrowing it'
    )


def test_requirements_test_txt_exists() -> None:
    """Sanity check: the file CONTRIBUTING tells an operator to pip install into the container really
    exists."""
    assert (REPO_ROOT / 'requirements' / 'requirements-test.txt').exists()


def test_readme_docker_only_test_path_installs_test_deps_first() -> None:
    section = CONTRIBUTING[CONTRIBUTING.index('Docker-only path') :][:700]
    assert 'cp requirements/requirements-test.txt api:/tmp/requirements-test.txt' in section, (
        f'CONTRIBUTING must copy requirements/requirements-test.txt into the container (the image does not ship it):\n{section}'
    )
    assert 'pip install -r /tmp/requirements-test.txt' in section, (
        f"F-31: CONTRIBUTING's Docker-only test path must install test deps into "
        f'the running container first -- the production image ships '
        f'without pytest:\n{section}'
    )
    assert 'already has\nevery test dependency installed' not in README
    assert 'already has every test dependency installed' not in README


def test_readme_examples_that_call_the_api_say_where_the_key_comes_from() -> None:
    """Every API call needs a person's key: the walker takes it into the container, the wheel script reads
    it from the host's environment, and the walker's in-network http address is allowed for it."""
    command = WALKTHROUGH.index('python scripts/curation/bulk_ingest.py')
    walker = WALKTHROUGH[command - 160 : command + 120]
    assert 'exec -e OP_API_KEY' in walker
    assert '--allow-insecure-http' in walker
    command = WHEEL_GUIDE.index('.venv/bin/python scripts/examples/wheel_example_live.py')
    assert 'OP_API_KEY' in WHEEL_GUIDE[command - 400 : command]
