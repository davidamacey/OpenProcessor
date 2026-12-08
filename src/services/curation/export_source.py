"""Where an exporter gets its rows: the manifest of one snapshot, and the export's id.

The exporters hold an :class:`ExportSource` and never a database session of their own: the source
writes the selection (:func:`~src.db.repos.export_reads.export_cohort`) into a manifest file in one
``REPEATABLE READ`` transaction and closes it, so no transaction is open while the files are copied.
A test gives the exporter a source that writes a fake manifest.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from src.db.repos.dataset_exports import insert_export, new_export_id
from src.db.repos.export_reads import export_cohort, write_export_manifest, write_region_manifest
from src.db.session import project_tx
from src.services.curation.export_choice import ExportChoice, resolve_export_choice
from src.services.curation.identity_text_mode import project_mode, require_text_admitted


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter


class ExportSource(Protocol):
    async def resolve_choice(self, override: Sequence[str] | None) -> ExportChoice:
        """The training-set detector choice this export is cut with: the request's ``override``
        (served detector ids) or the project's saved choice. Resolved once per export; the same
        ``analyser_ids`` go to every manifest the export writes."""
        ...

    async def new_export_id(self) -> uuid.UUID:
        """The id the export carries in its ``manifest.json`` (taken before it writes a file)."""
        ...

    async def require_identity_text_admitted(self) -> None:
        """Refuse an export that carries the readings of text on objects while the project's
        effective mode is ``off`` (the one gate of the mode, see ``identity_text_mode``).

        Raises:
            IdentityTextOffError: the mode is ``off``.
        """
        ...

    async def write_manifest(
        self,
        path: Path,
        item_filter: ItemFilter | None,
        *,
        excluded_detector_ids: Sequence[int],
        negatives: bool,
    ) -> int:
        """Write the selection to ``path`` (see :func:`write_export_manifest`) without the objects
        of the switched-off detectors; with ``negatives`` the reviewed-negative frames of the
        project too. Returns the rows written."""
        ...

    async def write_region_manifest(
        self,
        path: Path,
        *,
        statuses: Sequence[str],
        empty_statuses: Sequence[str],
        class_ids: Sequence[int],
        excluded_detector_ids: Sequence[int],
        empty_bg_ratio: float,
        sample_seed: int,
        negatives: bool,
        with_identity_text: bool,
    ) -> int:
        """Write the region cohort and its sample of empty frames to ``path`` (see
        :func:`write_region_manifest`); with ``negatives`` the reviewed-negative frames too, with
        ``with_identity_text`` the reading of each box."""
        ...

    async def record_export(
        self,
        export_id: uuid.UUID,
        *,
        kind: str,
        class_names: Sequence[str],
        manifest_sha256: str,
        artifact_prefix: str,
        split_seed: int,
        photo_keys: Iterable[int],
    ) -> int:
        """Record the export and the photos it holds (see :func:`insert_export`); returns the
        members stored."""
        ...


class DbExportSource:
    """The source of a project's export on the request's session."""

    def __init__(self, session: AsyncSession, project_id: uuid.UUID) -> None:
        self._session = session
        self._project = project_id

    async def resolve_choice(self, override: Sequence[str] | None) -> ExportChoice:
        async with project_tx(self._session, self._project):
            return await resolve_export_choice(self._session, self._project, override)

    async def new_export_id(self) -> uuid.UUID:
        async with project_tx(self._session, self._project):
            return await new_export_id(self._session)

    async def require_identity_text_admitted(self) -> None:
        async with project_tx(self._session, self._project):
            mode = await project_mode(self._session, self._project)
        # every region box of an export is a reading of text on an object: the same rule as a share
        require_text_admitted(mode, marked=True, action='exported')

    async def write_manifest(
        self,
        path: Path,
        item_filter: ItemFilter | None,
        *,
        excluded_detector_ids: Sequence[int],
        negatives: bool,
    ) -> int:
        # The class families of the filter resolve in a short transaction of their own; the items
        # themselves are read only inside the manifest's snapshot.
        async with project_tx(self._session, self._project):
            cohort = await export_cohort(
                self._session,
                self._project,
                item_filter,
                excluded_detector_ids=excluded_detector_ids,
            )
        async with project_tx(self._session, self._project):
            return await write_export_manifest(
                self._session,
                cohort,
                path,
                excluded_detector_ids=excluded_detector_ids,
                negatives_project=self._project if negatives else None,
            )

    async def write_region_manifest(
        self,
        path: Path,
        *,
        statuses: Sequence[str],
        empty_statuses: Sequence[str],
        class_ids: Sequence[int],
        excluded_detector_ids: Sequence[int],
        empty_bg_ratio: float,
        sample_seed: int,
        negatives: bool,
        with_identity_text: bool,
    ) -> int:
        async with project_tx(self._session, self._project):
            return await write_region_manifest(
                self._session,
                self._project,
                path,
                statuses=statuses,
                empty_statuses=empty_statuses,
                class_ids=class_ids,
                excluded_detector_ids=excluded_detector_ids,
                empty_bg_ratio=empty_bg_ratio,
                sample_seed=sample_seed,
                negatives_project=self._project if negatives else None,
                with_identity_text=with_identity_text,
            )

    async def record_export(
        self,
        export_id: uuid.UUID,
        *,
        kind: str,
        class_names: Sequence[str],
        manifest_sha256: str,
        artifact_prefix: str,
        split_seed: int,
        photo_keys: Iterable[int],
    ) -> int:
        async with project_tx(self._session, self._project):
            return await insert_export(
                self._session,
                self._project,
                export_id,
                kind=kind,
                class_names=class_names,
                manifest_sha256=manifest_sha256,
                artifact_prefix=artifact_prefix,
                split_seed=split_seed,
                job_id=None,
                photo_keys=photo_keys,
            )
