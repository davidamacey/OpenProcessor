"""Single-image ingestion with category routing, near-duplicate marking and OCR."""

import logging
from dataclasses import asdict
from typing import Any

import numpy as np
from opensearchpy.exceptions import OpenSearchException

from src.clients.opensearch.client import OpenSearchClient
from src.config.faces import faces_enabled
from src.domain.content_ref import PhotoFile
from src.services import engine_inference
from src.services.core_encoder import core_encoder
from src.services.inference import InferenceService
from src.services.visual_search.batch_documents import held_bytes, landmarks_for
from src.utils.upstream_errors import UpstreamError


logger = logging.getLogger(__name__)


def _duplicate(
    image_id: str, image_hash: str, existing_id: str, existing_path: str | None
) -> dict[str, Any]:
    """The answer for bytes a stored image already holds."""
    logger.info(f'Duplicate detected: {image_id} matches {existing_id}')
    return {
        'status': 'duplicate',
        'image_id': image_id,
        'existing_image_id': existing_id,
        'existing_image_path': existing_path,
        'imohash': image_hash,
        'message': 'Image already exists in index (same content)',
    }


async def _run_pipelines(
    photo: engine_inference.Photo,
    *,
    enable_detection: bool,
    enable_clip: bool,
    enable_faces: bool,
    enable_ocr: bool,
) -> engine_inference.CoreProducts:
    """One engine call with the enabled pipelines (none enabled: no call)."""
    if not (enable_detection or enable_clip or enable_faces or enable_ocr):
        return engine_inference.CoreProducts(0, 0)
    return await engine_inference.core_products(
        photo,
        'ingest_core',
        detect=enable_detection,
        crops=enable_detection,
        frame=enable_clip,
        faces=enable_faces,
        face_embed=enable_faces,
        ocr=enable_ocr,
    )


def _index_vectors(
    products: engine_inference.CoreProducts, enable_detection: bool
) -> tuple[np.ndarray, dict[str, Any]]:
    """The image's global vector and the box fields ``OpenSearchClient.ingest_image`` takes."""
    if products.frame is not None:
        global_embedding = products.frame
    else:
        # The index needs a vector even when the frame encoder is off
        global_embedding = np.zeros(core_encoder().frame.width, dtype=np.float32)
    found = products.detection or {}
    if not (enable_detection and found.get('num_dets', 0) > 0):
        return global_embedding, {
            'box_embeddings': None,
            'normalized_boxes': None,
            'det_classes': None,
            'det_scores': None,
        }
    return global_embedding, {
        'box_embeddings': np.array(found.get('box_embeddings', [])),
        'normalized_boxes': np.array(found.get('normalized_boxes', [])),
        'det_classes': np.asarray(found.get('classes', [])).tolist(),
        'det_scores': np.asarray(found.get('scores', [])).tolist(),
    }


class IngestSingleMixin:
    opensearch: OpenSearchClient
    inference: InferenceService

    # =========================================================================
    # Ingestion Operations (Auto-Routes to Category Indexes)
    # =========================================================================

    async def ingest_image(
        self,
        image_bytes: bytes | PhotoFile,
        image_id: str,
        image_path: str | None = None,
        metadata: dict[str, Any] | None = None,
        skip_duplicates: bool = True,
        detect_near_duplicates: bool = True,
        enable_ocr: bool = True,
        enable_detection: bool = True,
        enable_faces: bool = True,
        enable_clip: bool = True,
    ) -> dict[str, Any]:
        """
        Ingest single image with auto-routing to category indexes.

        Pipeline:
        1. Compute imohash for exact duplicate detection
        2. Check if the same bytes are already stored (imohash, confirmed by SHA-256)
        3. One engine call: detection with a crop vector per box, the frame vector, faces and text
        4. Read the global + box embeddings from its answer
        5. Route to appropriate indexes:
           - Global embedding -> visual_search_global
           - Person detections -> visual_search_people
           - Vehicle detections -> visual_search_vehicles
        6. Mark the image for the core grouping job and list its near-duplicate candidates
           (if enabled; the group appears once ``near_dup_core_group`` has run)
        7. Index the text the engine read (if enable_ocr=True)

        Args:
            image_bytes: Raw JPEG/PNG bytes, or the file the engine reads by its key
            image_id: Unique identifier for the image
            image_path: Optional file path (for retrieval)
            metadata: Optional metadata dictionary
            skip_duplicates: If True, skip processing if image hash already exists.
                           Set to False for benchmarks. Default: True (production).
            detect_near_duplicates: If True, mark the image for the single-writer core
                           grouping job and list its near-duplicate candidates. Default: True.
            enable_ocr: If True, run OCR and index detected text.
                           Default: True.

        Returns:
            dict with status, routing info, and counts per category
        """
        # Imported here: the near-duplicate services and src.core import the app's dependency
        # module, which imports this one.
        from src.core.exceptions import EngineUnavailableError, RequestRejectedError
        from src.services.near_duplicates import (
            content_key,
            core_candidates,
            core_content,
            core_pending,
        )

        enable_faces = enable_faces and faces_enabled()
        try:
            # 1. Compute imohash for duplicate detection
            if isinstance(image_bytes, PhotoFile):
                image_hash, file_size = image_bytes.content.imohash, image_bytes.content.size
            else:
                image_hash = content_key.content_imohash(image_bytes)
                file_size = len(image_bytes)

            # 2. Check for duplicates if enabled: imohash finds the stored image, SHA-256 confirms
            if skip_duplicates:
                (holder,) = await core_content.resolve_holders(
                    self.opensearch.client, [(image_hash, held_bytes(image_bytes))]
                )
                if holder is not None:
                    return _duplicate(image_id, image_hash, holder.image_id, holder.image_path)

            products = await _run_pipelines(
                image_bytes,
                enable_detection=enable_detection,
                enable_clip=enable_clip,
                enable_faces=enable_faces,
                enable_ocr=enable_ocr,
            )
            if products.faces_error is not None:
                raise UpstreamError('frame_engine', products.faces_error)
            result = products.detection or {'num_dets': 0}
            face_result = products.faces or {'num_faces': 0}

            global_embedding, boxes = _index_vectors(products, enable_detection)

            # The content row goes before the images document it describes (one transaction
            # under the imohash lock: a concurrent copy of these bytes loses here).
            if skip_duplicates:
                claims = await content_key.claim_many_core(
                    [
                        content_key.CoreEntry(
                            image_hash, image_id, image_path or image_id, held_bytes(image_bytes)
                        )
                    ]
                )
                if image_id in claims.duplicates:
                    won = claims.duplicates[image_id]
                    return _duplicate(image_id, image_hash, won.holder or '', won.holder_path)
                if image_id in claims.conflicts:
                    return {
                        'status': 'error',
                        'image_id': image_id,
                        'error': claims.conflicts[image_id],
                    }

            # The pending row goes before the index write it describes (an extra row costs one
            # idempotent rescore; a missing one would leave a stale group nobody knows about).
            if detect_near_duplicates:
                await core_pending.record_pending([image_id], 'added')

            # Index in OpenSearch (auto-routes by class)
            ingest_result = await self.opensearch.ingest_image(
                image_id=image_id,
                image_path=image_path or image_id,
                global_embedding=global_embedding,
                **boxes,
                image_width=products.width or None,
                image_height=products.height or None,
                metadata=metadata,
                imohash=image_hash,
                file_size_bytes=file_size,
            )

            # Index faces if detected and enabled
            num_faces_indexed = 0
            if enable_faces and face_result.get('num_faces', 0) > 0:
                num_faces_indexed = await self._index_faces(
                    face_result, image_id, image_path or image_id
                )

            candidates = (
                await core_candidates.find_candidates(
                    self.opensearch.client, {image_id: global_embedding}
                )
                if detect_near_duplicates and ingest_result['global']
                else {}
            )

            response = {
                'status': 'success' if ingest_result['global'] else 'failed',
                'image_id': image_id,
                'num_detections': result['num_dets'],
                'num_faces': face_result.get('num_faces', 0),
                'embedding_norm': float(np.linalg.norm(global_embedding)),
                'imohash': image_hash,
                'indexed': {
                    'global': ingest_result['global'],
                    'vehicles': ingest_result['vehicles'],
                    'people': ingest_result['people'],
                    'faces': num_faces_indexed,
                    'skipped': ingest_result['skipped'],
                },
                'errors': ingest_result.get('errors', []),
            }

            if candidates.get(image_id):
                response['near_duplicate_candidates'] = [asdict(c) for c in candidates[image_id]]

            # 7. Run OCR and index text content (if enabled)
            if enable_ocr:
                ocr_info = await self._process_ocr(products.ocr, image_id, image_path)
                if ocr_info:
                    response['ocr'] = ocr_info

            return response

        except (EngineUnavailableError, RequestRejectedError):
            raise
        except Exception as e:
            logger.error(f'Failed to ingest image {image_id}: {e}')
            return {
                'status': 'error',
                'image_id': image_id,
                'error': str(e),
            }

    async def _index_faces(self, face_result: dict, image_id: str, image_path: str) -> int:
        """Index each detected face; one that fails to index is skipped, not fatal."""
        face_embeddings: list = face_result.get('face_embeddings', [])
        face_boxes: list = face_result.get('face_boxes', [])
        face_scores: list = face_result.get('face_scores', [])
        face_quality: list = face_result.get('face_quality', [])
        face_landmarks: list = face_result.get('face_landmarks', [])

        indexed = 0
        for i in range(min(len(face_embeddings), len(face_boxes))):
            if len(face_embeddings[i]) > 0:
                face_id = f'{image_id}_face_{i}'
                if face_landmarks and i >= len(face_landmarks):
                    logger.warning(
                        f'Not indexing {face_id}: face_landmarks_length_mismatch: '
                        f'{len(face_landmarks)} landmark entries for face {i}'
                    )
                    continue
                try:
                    await self.opensearch.index_face(
                        face_id=face_id,
                        image_id=image_id,
                        image_path=image_path,
                        embedding=face_embeddings[i],
                        box=face_boxes[i].tolist()
                        if hasattr(face_boxes[i], 'tolist')
                        else list(face_boxes[i]),
                        landmarks=landmarks_for(face_landmarks, i),
                        confidence=float(face_scores[i]) if len(face_scores) > i else 0.0,
                        quality=float(face_quality[i]) if len(face_quality) > i else 0.0,
                    )
                    indexed += 1
                except OpenSearchException as e:
                    logger.warning(f'Failed to index face {face_id}: {e}')
        return indexed

    async def _process_ocr(
        self,
        ocr_result: dict[str, Any] | None,
        image_id: str,
        image_path: str | None = None,
    ) -> dict[str, Any] | None:
        """
        Index the text the engine read and describe it for the response.

        Non-blocking - failures don't affect main ingestion.

        Args:
            ocr_result: the OCR part of the engine's answer (``None``: not asked)
            image_id: Image identifier
            image_path: Optional file path

        Returns:
            OCR info dict or None if no text detected
        """
        if (
            ocr_result is None
            or ocr_result.get('status') != 'success'
            or ocr_result.get('num_texts', 0) == 0
        ):
            return None  # No text detected or OCR failed
        try:
            full_text = ' '.join(ocr_result['texts'])
            await self.opensearch.index_ocr_results(
                image_id=image_id,
                image_path=image_path or image_id,
                texts=ocr_result['texts'],
                boxes=ocr_result['boxes'],
                boxes_normalized=ocr_result['boxes_normalized'],
                det_scores=ocr_result['det_scores'],
                rec_scores=ocr_result['rec_scores'],
                full_text=full_text,
            )

            logger.info(f'OCR indexed {ocr_result["num_texts"]} text regions for {image_id}')

            return {
                'num_texts': ocr_result['num_texts'],
                'full_text': full_text[:200]
                if len(full_text) > 200
                else full_text,  # Truncate for response
                'indexed': True,
            }

        except OpenSearchException as e:
            # Don't fail main ingestion if OCR indexing fails
            logger.warning(f'OCR processing failed for {image_id}: {e}')
            return None
