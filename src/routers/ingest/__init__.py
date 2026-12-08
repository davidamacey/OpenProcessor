"""Data ingestion router: ``POST /ingest/directory`` and its job.

``POST /ingest`` and ``POST /ingest/batch`` (and their ``/v1`` twins) are answered by the Rust front
(``contracts/json/front_routes.json``); only the directory routes, which start and read a job, live
here.
"""

from src.routers.ingest.directory import router


__all__ = ['router']
