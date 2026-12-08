"""Shared pieces of the live ingest, search and OCR tests: a throwaway project and public-free pictures.

The harness's stub frame engine (the native ``op-frame-engine --pipeline stub --stub-decode``) answers every photo of an
ingest, and its fake Triton (``docker/test/fake_triton.py``) the PE encoders, the OCR pipeline and
the host stage, with deterministic outputs, so the pictures only need to differ from each other:
solid colour blocks on a plain ground, generated here (no photograph). A project made here has a
primary-only ingest profile, so its photos take the engine stage (plan 13a, section 3).
"""

from __future__ import annotations

import io
import json
import re
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw

from ._compose import psql
from .conftest import API_PREFIX, VERIFY_DATA_DIR, create_project, request_when_free, wait_until


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


# The detector the fake Triton serves (docker/test/fake_triton.py: one box per picture).
DETECTOR_MODEL = 'yolov11_small_trt_end2end'
# The path of the harness data mount inside the API container (docker/test/compose.yml).
CONTAINER_IMAGES_ROOT = '/verify-data/images'


@dataclass(frozen=True)
class IngestProject:
    slug: str
    prefix: str

    @property
    def host_dir(self) -> Path:
        return VERIFY_DATA_DIR / 'images' / self.slug

    @property
    def container_dir(self) -> str:
        return f'{CONTAINER_IMAGES_ROOT}/{self.slug}'

    def count_rows(self, table: str, where: str = '') -> int:
        """The rows of ``table`` this project holds in the record."""
        return count_rows(self.slug, table, where)

    def photo_rows(self) -> list[dict[str, Any]]:
        """Every photo row of this project (``source_identifier``, ``source``, ``ingest_run_tag``)."""
        return photo_rows(self.slug)

    def wait_for_rows(self, table: str, at_least: int, timeout_s: float = 60.0) -> int:
        """Wait until ``table`` holds at least ``at_least`` rows of this project; return the count."""
        return wait_for_rows(self.slug, table, at_least, timeout_s)


def picture(colour: tuple[int, int, int], *, size: tuple[int, int] = (160, 120)) -> bytes:
    """A JPEG: a ``colour`` block on a mid-grey ground. Distinct colours embed apart."""
    img = Image.new('RGB', size, (128, 128, 128))
    w, h = size
    ImageDraw.Draw(img).rectangle((w // 5, h // 5, 4 * w // 5, 4 * h // 5), fill=colour)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=90)
    return buf.getvalue()


@contextmanager
def ingest_project(api: Any, stem: str, *, kind: str | None = None) -> Iterator[IngestProject]:
    """A fresh active project (a deleted slug is retired for good, so each run takes a new one);
    deleted with its image folder on exit. It is ready when ``create_project`` sees it active.
    ``kind`` is ``library`` for a library, else the route's default (a workspace)."""
    slug = f'{stem}{uuid.uuid4().hex[:6]}'
    create_project(api, slug, f'{stem} live', kind=kind)
    project = IngestProject(slug=slug, prefix=f'{API_PREFIX}/projects/{slug}')
    # Ingest answers 503 until the project has a detector; the fake Triton serves this one.
    created = api.post(
        f'{project.prefix}/ingest_profiles',
        json={'name': 'harness_detector', 'body': {'detectors': [{'model': DETECTOR_MODEL}]}},
    )
    assert created.status_code == 201, created.text
    activated = api.post(f'{project.prefix}/ingest_profiles/harness_detector/activate', json={})
    assert activated.status_code == 200, activated.text
    project.host_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield project
    finally:
        for path in sorted(project.host_dir.rglob('*'), reverse=True):
            if path.is_symlink() or path.is_file():
                path.unlink()
            else:
                path.rmdir()
        project.host_dir.rmdir()
        # A force-removed detection worker stays a running job until its liveness file ages out
        # (worker_liveness.DEFAULT_MAX_AGE_S, 120 s); the served project_busy answer says to retry.
        deleted = request_when_free(
            lambda: api.delete(f'{API_PREFIX}/projects/{slug}', params={'confirm': slug}),
            busy='project_busy',
            timeout=150.0,
        )
        assert deleted.status_code == 202, deleted.text


_TABLE_NAME = re.compile(r'[a-z_][a-z0-9_]*')


def count_statement(project: str, table: str, where: str = '') -> str:
    """``SELECT count(*)`` of the rows ``table`` holds for the project with this slug.

    The table name is checked against a plain identifier; the slug is written as a quoted literal.
    ``where`` is a condition written in the test itself (never built from a response).
    """
    if not _TABLE_NAME.fullmatch(table):
        raise ValueError(f'not a table name: {table!r}')
    slug = project.replace("'", "''")
    extra = f' AND ({where})' if where else ''
    return (
        f'SELECT count(*) FROM {table} '  # nosec B608 - the name was checked above
        f"WHERE project_id = (SELECT id FROM projects WHERE slug = '{slug}'){extra}"
    )


def count_rows(project: str, table: str, where: str = '') -> int:
    """How many rows of ``table`` (that meet ``where``) the project holds, read through
    ``_compose.psql`` (the superuser inside the postgres container: no published port, no
    password)."""
    return int(psql(count_statement(project, table, where)))


def photo_rows(project: str) -> list[dict[str, Any]]:
    """The ``photos`` rows of the project as dicts, in one statement (``row_to_json`` keeps a
    value with a separator or a newline in it intact)."""
    slug = project.replace("'", "''")
    out = psql(
        "SELECT coalesce(json_agg(row_to_json(p)), '[]') FROM ("
        'SELECT source_identifier, source, ingest_run_tag FROM photos '
        f"WHERE project_id = (SELECT id FROM projects WHERE slug = '{slug}')"  # nosec B608
        ') p'
    )
    rows: list[dict[str, Any]] = json.loads(out)
    return rows


def wait_for_rows(
    project: str, table: str, at_least: int, timeout_s: float, *, interval_s: float = 1.0
) -> int:
    """Poll ``count_rows`` once per ``interval_s`` until it reaches ``at_least``; return the count.

    Fails after ``timeout_s`` with a message that names the table and the last count seen.
    """
    seen = 0

    def reached() -> bool:
        nonlocal seen
        seen = count_rows(project, table)
        return seen >= at_least

    if not wait_until(reached, timeout=timeout_s, interval=interval_s):
        raise AssertionError(
            f'{table} of project {project!r} holds {seen} rows after {timeout_s} s, '
            f'wanted at least {at_least}'
        )
    return seen
