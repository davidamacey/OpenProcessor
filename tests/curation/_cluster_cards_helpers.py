"""Shared builders for the cluster-card tests: card rows, a patched record and the routers over it.

The SQL of the reads is covered by ``tests/db/test_cluster_cards_plans.py`` and
``tests/db/test_cluster_card_reads.py`` (pending the wave run); these helpers stand in for the
repository module, so a test here reads what the service and the routes do with the rows.
"""

from __future__ import annotations

import contextlib
import uuid
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

from src.db.repos import cluster_card_reads as reads
from src.services.curation import cluster_cards
from src.services.curation.cluster_cards import ClusterListParams, list_cluster_cards
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import datetime as dt


PARTITION = uuid.UUID(int=0xA11CE)


def uid(n: int) -> uuid.UUID:
    """A fixed cluster identity for test cluster ``n``."""
    return uuid.UUID(f'00000000-0000-7000-8000-{n:012d}')


def card_row(
    cid: int,
    size: int,
    classes: list[tuple[str, int]] | None = None,
    *,
    labelled: int | None = None,
    validated: int = 0,
    detectors: dict[str, int] | None = None,
    conf: tuple[float, int] | None = None,
    review: dict[str, int] | None = None,
    updated: dt.datetime | None = None,
    dup_groups: int = 0,
) -> reads.CardRow:
    """The numbers of cluster ``cid`` (see :func:`uid`) as the record read returns them."""
    top = classes if classes is not None else [('van', size)]
    return reads.CardRow(
        cluster_uid=uid(cid),
        n=size,
        labelled=sum(n for _k, n in top) if labelled is None else labelled,
        validated=validated,
        conf_n=0 if conf is None else conf[1],
        conf_sum=0.0 if conf is None else conf[0] * conf[1],
        max_updated=updated,
        review=review if review is not None else {},
        top_classes=top[:3],
        detectors=detectors or {},
        dup_groups=dup_groups,
    )


class Record:
    """What the patched repository answers, and the calls it saw."""

    def __init__(self, rows: list[reads.CardRow], *, filling: bool = False, serving: bool = True):
        self.rows = rows
        self.calls: dict[str, list[Any]] = {'cards': [], 'filtered': [], 'reps': []}
        self.serving = reads.Serving(PARTITION, filling) if serving else None

    async def serving_partition(self, *_a: Any, **_k: Any) -> reads.Serving | None:
        return self.serving

    async def card_rows(self, *a: Any, **k: Any) -> list[reads.CardRow]:
        self.calls['cards'].append(k)
        only = k.get('only')
        return [r for r in self.rows if only is None or r.cluster_uid == only]

    async def filtered_card_rows(self, *a: Any, **k: Any) -> list[reads.CardRow]:
        self.calls['filtered'].append((a, k))
        return self.rows

    async def cluster_page(self, _session: Any, part: Any, **k: Any) -> list[dict[str, Any]]:
        """Rows ``k0`` (live size), ``k1`` (cluster) after the keyset ``after``, up to ``limit``."""
        self.calls['page'] = [k]
        ordered = sorted(self.rows, key=lambda r: (-r.n, str(r.cluster_uid)))
        after = k.get('after')
        if after is not None:
            ordered = [
                r for r in ordered if (-r.n, str(r.cluster_uid)) > (-after[0], str(after[1]))
            ]
        return [{'k0': r.n, 'k1': r.cluster_uid} for r in ordered[: k['limit']]]

    async def representatives(
        self, session: Any, project: Any, part: Any, uids: Any, *, per_cluster: int
    ) -> dict[uuid.UUID, list[reads.Representative]]:
        self.calls['reps'].append((list(uids), per_cluster))
        return {
            u: [
                reads.Representative(
                    u, uuid.UUID(int=n + 1), 0.9 - n / 10, 'van', 'aaaaaaaaaaaa', 11
                )
            ]
            for u in uids
            for n in range(1)
        }


def patch_record(monkeypatch: Any, record: Record, *, hidden: dict[str, Any] | None = None) -> None:
    """Route the service's reads to ``record``; the transaction and the hidden counts are stubs."""

    @contextlib.asynccontextmanager
    async def project_tx(_session: Any, _project: Any) -> Any:
        yield None

    monkeypatch.setattr(cluster_cards, 'project_tx', project_tx)
    monkeypatch.setattr(cluster_cards, 'current_project_id', lambda: uuid.UUID(int=7))
    monkeypatch.setattr(cluster_cards.reads, 'serving', record.serving_partition)
    monkeypatch.setattr(cluster_cards.reads, 'card_rows', record.card_rows)
    monkeypatch.setattr(cluster_cards.reads, 'filtered_card_rows', record.filtered_card_rows)
    monkeypatch.setattr(cluster_cards.reads, 'representatives', record.representatives)
    monkeypatch.setattr(cluster_cards.reads, 'cluster_page', record.cluster_page)
    monkeypatch.setattr(
        cluster_cards,
        'hidden_wire',
        AsyncMock(return_value=hidden or {'test_holdout': 0, 'excluded': 0, 'capped': False}),
    )


def params(**over: Any) -> ClusterListParams:
    base: dict[str, Any] = {'per_cluster': 0, 'max_clusters': 100}
    base.update(over)
    return ClusterListParams(**base)


async def list_cards(monkeypatch: Any, rows: list[reads.CardRow], **over: Any) -> dict[str, Any]:
    """The response as the wire dict, over a record holding ``rows``."""
    patch_record(monkeypatch, Record(rows))
    return dict(await list_cluster_cards(fake_session(), params(**over)))


async def cards_by_id(
    monkeypatch: Any, *rows: reads.CardRow, **over: Any
) -> dict[str, dict[str, Any]]:
    resp = await list_cards(monkeypatch, list(rows), **over)
    return {c['cluster_uid']: c for c in resp['items']}


def curation_client(monkeypatch: Any, record: Record) -> Any:
    """The real curation routers over ``record`` (no database: the session dependency yields ``None``)."""
    from _curation_app import mount_curation_routers
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router
    from src.services.curation.cluster_empty_state import PartitionState

    async def no_database() -> Any:
        yield None

    patch_record(monkeypatch, record)
    monkeypatch.setattr('src.routers.curation.clusters.attach_display_nos', AsyncMock())
    monkeypatch.setattr(
        'src.routers.curation.clusters.read_partition_state',
        AsyncMock(return_value=PartitionState(serving=True, pending=None)),
    )
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = no_database
    return TestClient(app)


__all__ = [
    'PARTITION',
    'Record',
    'card_row',
    'cards_by_id',
    'curation_client',
    'list_cards',
    'params',
    'patch_record',
    'uid',
]
