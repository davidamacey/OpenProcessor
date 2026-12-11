"""The ``settings_defaults`` axis of project ``clone_settings``: the source's
settings document, i.e. the strategy defaults, the ingest policy, the VLM policy and the processing
choice, and the mode of text on an object (never a reading)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import bind_project, current_project_id
from src.db.session import async_session_factory
from src.domain import processing_words
from src.domain.processing_choice import ChoiceError
from src.services.curation import processing_store
from src.services.curation.identity_text_policy import clone_policy
from src.services.curation.ingest_policy import IngestPolicyBody
from src.services.curation.ingest_policy_store import get_ingest_policy, put_ingest_policy
from src.services.curation.vlm_policy import VlmPolicyBody
from src.services.curation.vlm_policy_store import get_vlm_policy, put_vlm_policy
from src.services.rejections import rejection


if TYPE_CHECKING:
    from src.config.projects import ProjectRecord
    from src.domain.processing_choice import ProcessingChoice


def _refused(err: ChoiceError) -> Exception:
    return rejection(
        422,
        'processing_invalid',
        processing_words.refusal(err.reason, err.stage),
        reason=err.reason,
        stage=err.stage,
    )


async def _source_choice(source: ProjectRecord) -> ProcessingChoice | None:
    """The source's stored processing choice, ``None`` when it never stored one (the target then
    keeps its default). A stored choice that breaks the rules refuses the clone: it is never copied.
    Runs under the source's read-only bind."""
    async with async_session_factory()() as session:
        try:
            stored = await processing_store.read(session, current_project_id(), source.kind)
        except processing_store.StoredChoiceInvalidError as exc:
            raise _refused(exc.error) from exc
    return stored.choice if stored.row is not None and stored.row.processing is not None else None


async def clone_settings_document(*, source: ProjectRecord, target_record: ProjectRecord) -> None:
    """Copy the source's strategy defaults, ingest policy, VLM policy, processing choice (its stages
    but ``faces``, a library setting) and the mode of text on an object (never a reading) into the
    target (a source that never wrote a policy leaves the target on the defaults). A processing choice
    the target's kind cannot run refuses the clone before anything is written."""
    from src.services.curation.settings_store import get_curation_settings, update_curation_settings

    with bind_project(source, read_only=True):
        source_settings = await get_curation_settings(fresh=True)
        source_policy = await get_ingest_policy()
        source_vlm_policy = await get_vlm_policy()
        source_id = current_project_id()
        source_choice = await _source_choice(source)
    if source_choice is not None:
        # before the first write: a choice the target's kind cannot run refuses the clone whole
        try:
            processing_store.check_clone(source_choice, target_record.kind)
        except ChoiceError as err:
            raise _refused(err) from err
    with bind_project(target_record):
        target_settings = await get_curation_settings(fresh=True)
        await update_curation_settings(
            dict(source_settings.get('defaults', {})),
            expected_revision=target_settings['revision'],
        )
        if source_policy.revision:
            await put_ingest_policy(
                IngestPolicyBody(**source_policy.model_dump(exclude={'revision'})),
                expected_revision=(await get_ingest_policy()).revision,
            )
        if source_vlm_policy.revision:
            await put_vlm_policy(
                VlmPolicyBody(**source_vlm_policy.model_dump(exclude={'revision'})),
                expected_revision=(await get_vlm_policy()).revision,
            )
        target_id = current_project_id()
    async with async_session_factory()() as session:
        if source_choice is not None:
            await processing_store.clone_choice(
                session, target_id, target_record.kind, source_choice
            )
        await clone_policy(session, source_id, target_id)
