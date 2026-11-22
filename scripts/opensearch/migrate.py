"""The one place that creates the OpenSearch indexes (review fix R-7).

Called once by ``scripts/db/migrate.py`` after Alembic and the default-project bootstrap, in the
one-shot ``db-migrate`` step, so no API worker repeats it. Idempotent: an index that already
carries the current schema stamp costs one read and no write.

Only the deployment-wide ``visual_search_*`` indexes are created; no project owns a search index.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass, field

from src.clients.opensearch.client import OpenSearchClient
from src.clients.opensearch.indexes import CoreIndexEncoderMismatchError
from src.config.env import env_str
from src.core.logging import get_logger
from src.db.engine import run_with_engine
from src.services.core_encoder import core_index_spec


logger = get_logger(__name__)


class IndexMigrationError(RuntimeError):
    """An index could not be created or migrated; ``db-migrate`` fails and nothing starts."""


@dataclass
class MigrateReport:
    global_indexes: dict[str, bool] = field(default_factory=dict)


async def migrate(global_client: OpenSearchClient) -> MigrateReport:
    """Create the global indexes that are missing; raise when one cannot be created."""
    report = MigrateReport(await global_client.create_all_indexes(force_recreate=False))
    failed = [name for name, ok in report.global_indexes.items() if not ok]
    if failed:
        raise IndexMigrationError(f'could not create the global indexes: {", ".join(failed)}')
    logger.info('opensearch_migrate_global', indexes=sorted(report.global_indexes))
    return report


async def run() -> MigrateReport:
    """The whole step: what ``db-migrate`` runs after Alembic and the default-project bootstrap."""
    client = OpenSearchClient(
        hosts=[env_str('OPENSEARCH_URL', 'http://opensearch:9200')], core=core_index_spec()
    )
    try:
        return await migrate(client)
    finally:
        await client.close()


async def run_core_indexes_step() -> dict[str, bool]:
    """Step ``core-indexes``: delete and recreate the core indexes at the chosen encoder's width.

    Deletes every stored core vector (global, vehicles, people, faces, ocr); the photos are
    ingested again afterwards.
    """
    client = OpenSearchClient(
        hosts=[env_str('OPENSEARCH_URL', 'http://opensearch:9200')], core=core_index_spec()
    )
    try:
        return await client.create_all_indexes(force_recreate=True)
    finally:
        await client.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--step', choices=('core-indexes',), help='run only this step (default: the migrate)'
    )
    args = parser.parse_args(argv)
    try:
        if args.step is None:
            asyncio.run(run_with_engine(run(), 'op-migrate', one_shot=True))
        else:
            created = asyncio.run(
                run_with_engine(run_core_indexes_step(), 'op-migrate', one_shot=True)
            )
            failed = sorted(name for name, ok in created.items() if not ok)
            if failed:
                sys.stderr.write(f'core indexes not recreated: {", ".join(failed)}\n')
                return 1
    except CoreIndexEncoderMismatchError as exc:
        sys.stderr.write(f'{exc}\n')
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
