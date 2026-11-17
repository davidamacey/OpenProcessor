"""Index creation, HNSW tuning and deletion for the visual-search indexes."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from opensearchpy.exceptions import OpenSearchException, RequestError

from src.clients.opensearch.names import IndexName
from src.config.faces import faces_enabled


if TYPE_CHECKING:
    from opensearchpy import AsyncOpenSearch


logger = logging.getLogger(__name__)

# The projection of the current core run (``near_dup_core_group``): research near-duplicates plan
# 5.3, with the cosine to the representative the ``/query/duplicates`` wire shape shows.
CORE_NEAR_DUP_MAPPING = {
    'near_dup_group_id': {'type': 'keyword'},
    'near_dup_is_representative': {'type': 'boolean'},
    'near_dup_group_size': {'type': 'integer'},
    'near_dup_cosine_to_rep': {'type': 'float'},
    'near_dup_run_id': {'type': 'keyword'},
}

_KNN_INDEX_SETTINGS = {'index': {'number_of_shards': 1, 'number_of_replicas': 0, 'knn': True}}

#: ArcFace width: the face index does not follow the core encoder.
FACE_DIM = 512
CORE_REINDEX_STEP = 'python -m scripts.opensearch.migrate --step core-indexes'


@dataclass(frozen=True)
class CoreIndexSpec:
    """What the core indexes are made of: the encoder choice, its widths and its stamps.

    The caller builds it from ``src.services.core_encoder`` (a client may not import services).
    A stamp is ``core_space(target)``; the global index holds frame vectors, the vehicle and
    people indexes crop vectors.
    """

    encoder: str  # the OP_CORE_ENCODER value
    frame_width: int
    crop_width: int
    frame_stamp: str
    crop_stamp: str


class CoreIndexEncoderMismatchError(RuntimeError):
    """The stored core vectors are of another encoder than the one the setting makes."""


def _space_of(stamp: str | None) -> str:
    return stamp.split('@', 1)[0] if stamp else 'no recorded encoder'


def stamp_mismatch(
    found: str | None, expected: str, encoder: str, *, documents: int
) -> CoreIndexEncoderMismatchError | None:
    """The refusal for an index stamped ``found`` when ``expected`` is wanted, or ``None``.

    An index with no documents never refuses: it is recreated. The sentence names both spaces
    and the way out; the start-up probe and index creation use this one.
    """
    if found == expected or documents == 0:
        return None
    return CoreIndexEncoderMismatchError(
        f'the core indexes hold vectors of {_space_of(found)}, '
        f'OP_CORE_ENCODER={encoder} makes {_space_of(expected)}; set it back, or run '
        f'`{CORE_REINDEX_STEP}` (it deletes the stored core vectors) and ingest the photos again'
    )


class IndexesMixin:
    """Index creation, HNSW tuning and deletion for the visual-search indexes."""

    client: AsyncOpenSearch
    core: CoreIndexSpec | None

    # =========================================================================
    # HNSW Configuration by Index Type
    # =========================================================================

    def _core_spec(self) -> CoreIndexSpec:
        if self.core is None:
            msg = 'the core indexes need the core encoder: build the client with core=CoreIndexSpec(...)'
            raise RuntimeError(msg)
        return self.core

    def _width(self, index_type: IndexName) -> int:
        """The vector width of an index: ArcFace for faces, else the core encoder's."""
        if index_type is IndexName.FACES:
            return FACE_DIM
        spec = self._core_spec()
        return spec.frame_width if index_type is IndexName.GLOBAL else spec.crop_width

    def _stamp(self, index_type: IndexName) -> dict[str, Any]:
        """The ``_meta`` of an index that holds core encoder vectors."""
        spec = self._core_spec()
        stamp = spec.frame_stamp if index_type is IndexName.GLOBAL else spec.crop_stamp
        return {'_meta': {'space': stamp}}

    def _knn_vector(self, index_type: IndexName) -> dict:
        """The cosine HNSW ``knn_vector`` field mapping for ``index_type``."""
        hnsw = self._get_hnsw_config(index_type)
        return {
            'type': 'knn_vector',
            'dimension': self._width(index_type),
            'method': {
                'name': 'hnsw',
                'space_type': 'cosinesimil',
                'engine': 'faiss',
                'parameters': {'ef_construction': hnsw['ef_construction'], 'm': hnsw['m']},
            },
        }

    def _get_hnsw_config(self, index_type: IndexName) -> dict:
        """
        Get optimized HNSW parameters for each index type.

        Different use cases require different quality/speed tradeoffs:
        - Global: Balanced (general scene matching)
        - Vehicles: Smaller index, faster search
        - People: Common queries, higher quality
        - Faces: Identity matching requires highest precision
        """
        configs = {
            IndexName.GLOBAL: {
                'ef_construction': 512,
                'm': 16,
                'ef_search': 256,
            },
            IndexName.VEHICLES: {
                'ef_construction': 256,
                'm': 12,
                'ef_search': 128,
            },
            IndexName.PEOPLE: {
                'ef_construction': 512,
                'm': 16,
                'ef_search': 256,
            },
            IndexName.FACES: {
                'ef_construction': 1024,
                'm': 32,
                'ef_search': 512,
            },
        }
        return configs.get(index_type, configs[IndexName.GLOBAL])

    # =========================================================================
    # Multi-Index Creation Methods
    # =========================================================================

    async def create_all_indexes(self, force_recreate: bool = False) -> dict[str, bool]:
        """
        Create all category-specific indexes.

        Args:
            force_recreate: Delete existing indexes if present

        Returns:
            Dict mapping index name to creation success
        """
        results = {}
        results[IndexName.GLOBAL.value] = await self.create_global_index(force_recreate)
        results[IndexName.VEHICLES.value] = await self.create_vehicles_index(force_recreate)
        results[IndexName.PEOPLE.value] = await self.create_people_index(force_recreate)
        # Faces off: do not recreate a purged index empty on every boot (#379).
        if faces_enabled():
            results[IndexName.FACES.value] = await self.create_faces_index(force_recreate)
        results[IndexName.OCR.value] = await self.create_ocr_index(force_recreate)
        return results

    async def create_global_index(self, force_recreate: bool = False) -> bool:
        """
        Create visual_search_global index for whole image embeddings.

        Schema:
        - image_id (keyword): Unique identifier
        - image_path (keyword): File path or URL
        - global_embedding (knn_vector): core encoder frame vector
        - cluster_id (integer): FAISS IVF cluster assignment
        - cluster_distance (float): Distance to cluster centroid
        - width, height (integer): Image dimensions
        - metadata (object): Flexible metadata
        - indexed_at (date): Ingestion timestamp
        - clustered_at (date): Cluster assignment timestamp
        """
        index_name = IndexName.GLOBAL.value

        index_body = {
            'settings': _KNN_INDEX_SETTINGS,
            'mappings': {
                **self._stamp(IndexName.GLOBAL),
                'properties': {
                    'image_id': {'type': 'keyword'},
                    'image_path': {'type': 'keyword'},
                    'global_embedding': self._knn_vector(IndexName.GLOBAL),
                    'cluster_id': {'type': 'integer'},
                    'cluster_distance': {'type': 'float'},
                    'width': {'type': 'integer'},
                    'height': {'type': 'integer'},
                    'metadata': {'type': 'object', 'enabled': True},
                    'indexed_at': {'type': 'date'},
                    'clustered_at': {'type': 'date'},
                    # Duplicate detection fields
                    'imohash': {'type': 'keyword'},  # Fast constant-time hash (48KB sampled)
                    'file_size_bytes': {'type': 'long'},  # For additional verification
                    **CORE_NEAR_DUP_MAPPING,
                },
            },
        }

        created = await self._create_index(index_name, index_body, force_recreate)
        if created:
            # An index from an earlier version has no near-duplicate fields (a mapping cannot be
            # replaced, but a field can be added; the call is idempotent).
            await self.client.indices.put_mapping(
                index=index_name, body={'properties': CORE_NEAR_DUP_MAPPING}
            )
        return created

    async def create_vehicles_index(self, force_recreate: bool = False) -> bool:
        """
        Create visual_search_vehicles index for vehicle detections.

        Classes: car(2), motorcycle(3), bus(5), truck(7), boat(8)

        Schema:
        - detection_id (keyword): Unique ID (image_id + box index)
        - image_id (keyword): Source image ID
        - image_path (keyword): File path or URL
        - embedding (knn_vector): core encoder crop vector of the vehicle
        - cluster_id (integer): FAISS IVF cluster assignment
        - cluster_distance (float): Distance to cluster centroid
        - box (float[]): [x1, y1, x2, y2] normalized coordinates
        - class_id (integer): COCO class ID
        - class_name (keyword): Human-readable class name
        - confidence (float): Detection confidence
        - metadata (object): Flexible metadata
        - indexed_at (date): Ingestion timestamp
        - clustered_at (date): Cluster assignment timestamp
        """
        index_name = IndexName.VEHICLES.value

        index_body = {
            'settings': _KNN_INDEX_SETTINGS,
            'mappings': {
                **self._stamp(IndexName.VEHICLES),
                'properties': {
                    'detection_id': {'type': 'keyword'},
                    'image_id': {'type': 'keyword'},
                    'image_path': {'type': 'keyword'},
                    'embedding': self._knn_vector(IndexName.VEHICLES),
                    'cluster_id': {'type': 'integer'},
                    'cluster_distance': {'type': 'float'},
                    'box': {'type': 'float'},
                    'class_id': {'type': 'integer'},
                    'class_name': {'type': 'keyword'},
                    'confidence': {'type': 'float'},
                    'metadata': {'type': 'object', 'enabled': True},
                    'indexed_at': {'type': 'date'},
                    'clustered_at': {'type': 'date'},
                },
            },
        }

        return await self._create_index(index_name, index_body, force_recreate)

    async def create_people_index(self, force_recreate: bool = False) -> bool:
        """
        Create visual_search_people index for person detections.

        Schema:
        - detection_id (keyword): Unique ID (image_id + box index)
        - image_id (keyword): Source image ID
        - image_path (keyword): File path or URL
        - embedding (knn_vector): core encoder crop vector (appearance)
        - cluster_id (integer): FAISS IVF cluster assignment
        - cluster_distance (float): Distance to cluster centroid
        - box (float[]): [x1, y1, x2, y2] normalized coordinates
        - confidence (float): Detection confidence
        - has_face (boolean): Whether face was detected in this person
        - face_id (keyword): Link to face in visual_search_faces (optional)
        - metadata (object): Flexible metadata
        - indexed_at (date): Ingestion timestamp
        - clustered_at (date): Cluster assignment timestamp
        """
        index_name = IndexName.PEOPLE.value

        index_body = {
            'settings': _KNN_INDEX_SETTINGS,
            'mappings': {
                **self._stamp(IndexName.PEOPLE),
                'properties': {
                    'detection_id': {'type': 'keyword'},
                    'image_id': {'type': 'keyword'},
                    'image_path': {'type': 'keyword'},
                    'embedding': self._knn_vector(IndexName.PEOPLE),
                    'cluster_id': {'type': 'integer'},
                    'cluster_distance': {'type': 'float'},
                    'box': {'type': 'float'},
                    'confidence': {'type': 'float'},
                    'has_face': {'type': 'boolean'},
                    'face_id': {'type': 'keyword'},
                    'metadata': {'type': 'object', 'enabled': True},
                    'indexed_at': {'type': 'date'},
                    'clustered_at': {'type': 'date'},
                },
            },
        }

        return await self._create_index(index_name, index_body, force_recreate)

    async def create_faces_index(self, force_recreate: bool = False) -> bool:
        """
        Create visual_search_faces index for face identity matching.

        Future: Will use ArcFace embeddings (512-dim, identity-based)
        Currently: Placeholder for face detection integration

        Schema:
        - face_id (keyword): Unique face ID
        - image_id (keyword): Source image ID
        - image_path (keyword): File path or URL
        - person_detection_id (keyword): Link to person in visual_search_people
        - embedding (knn_vector): 512-dim face embedding (ArcFace)
        - cluster_id (integer): FAISS IVF cluster assignment
        - cluster_distance (float): Distance to cluster centroid
        - box (float[]): [x1, y1, x2, y2] face bounding box
        - landmarks (object): Facial landmarks (5-point)
        - confidence (float): Face detection confidence
        - quality_score (float): Face quality assessment
        - person_id (keyword): Identity cluster ID (same person)
        - person_name (keyword): Optional name label
        - is_reference (boolean): Reference face for person
        - metadata (object): Flexible metadata
        - indexed_at (date): Ingestion timestamp
        - clustered_at (date): Cluster assignment timestamp
        """
        index_name = IndexName.FACES.value

        index_body = {
            'settings': _KNN_INDEX_SETTINGS,
            'mappings': {
                'properties': {
                    'face_id': {'type': 'keyword'},
                    'image_id': {'type': 'keyword'},
                    'image_path': {'type': 'keyword'},
                    'person_detection_id': {'type': 'keyword'},
                    'embedding': self._knn_vector(IndexName.FACES),
                    'cluster_id': {'type': 'integer'},
                    'cluster_distance': {'type': 'float'},
                    'box': {'type': 'float'},
                    'landmarks': {
                        'type': 'object',
                        'properties': {
                            'left_eye': {'type': 'float'},
                            'right_eye': {'type': 'float'},
                            'nose': {'type': 'float'},
                            'left_mouth': {'type': 'float'},
                            'right_mouth': {'type': 'float'},
                        },
                    },
                    'confidence': {'type': 'float'},
                    'quality_score': {'type': 'float'},
                    'person_id': {'type': 'keyword'},
                    'person_name': {'type': 'keyword'},
                    'is_reference': {'type': 'boolean'},
                    'metadata': {'type': 'object', 'enabled': True},
                    'indexed_at': {'type': 'date'},
                    'clustered_at': {'type': 'date'},
                    'named_at': {'type': 'date'},
                    'merged_at': {'type': 'date'},
                    'merged_from': {'type': 'keyword'},
                    'cluster_assigned_at': {'type': 'date'},
                    'thumbnail_b64': {
                        'type': 'text',
                        'index': False,  # Don't index the base64 string for search
                    },
                }
            },
        }

        return await self._create_index(index_name, index_body, force_recreate)

    async def create_ocr_index(self, force_recreate: bool = False) -> bool:
        """
        Create visual_search_ocr index for text detection and recognition.

        Schema:
        - ocr_id (keyword): Unique OCR result ID (image_id + text index)
        - image_id (keyword): Source image ID
        - image_path (keyword): File path or URL
        - text (text): Detected text with trigram analyzer for fuzzy search
        - text_raw (keyword): Exact text for keyword matching
        - box (float[]): [x1,y1,x2,y2,x3,y3,x4,y4] quadrilateral coordinates
        - box_normalized (float[]): [x1, y1, x2, y2] axis-aligned normalized
        - det_score (float): Detection confidence
        - rec_score (float): Recognition confidence
        - language (keyword): Detected language (optional)
        - metadata (object): Flexible metadata
        - indexed_at (date): Ingestion timestamp
        """
        index_name = IndexName.OCR.value

        index_body = {
            'settings': {
                'index': {
                    'number_of_shards': 1,
                    'number_of_replicas': 0,
                    # OpenSearch rejects max_gram - min_gram > 1 unless raised.
                    'max_ngram_diff': 13,
                },
                'analysis': {
                    'analyzer': {
                        'trigram_analyzer': {
                            'type': 'custom',
                            'tokenizer': 'standard',
                            'filter': ['lowercase', 'trigram_filter'],
                        },
                    },
                    'filter': {
                        'trigram_filter': {
                            'type': 'ngram',
                            'min_gram': 2,
                            # The query is analysed with `standard` (one term
                            # per word), so a word only matches if it was
                            # indexed whole: grams must reach the longest
                            # word worth searching for.
                            'max_gram': 15,
                        },
                    },
                },
            },
            'mappings': {
                'properties': {
                    'ocr_id': {'type': 'keyword'},
                    'image_id': {'type': 'keyword'},
                    'image_path': {'type': 'keyword'},
                    'text': {
                        'type': 'text',
                        'analyzer': 'trigram_analyzer',
                        'search_analyzer': 'standard',
                    },
                    'text_raw': {'type': 'keyword'},
                    'box': {'type': 'float'},  # 8 coords: [x1,y1,x2,y2,x3,y3,x4,y4]
                    'box_normalized': {'type': 'float'},  # 4 coords: [x1,y1,x2,y2]
                    'det_score': {'type': 'float'},
                    'rec_score': {'type': 'float'},
                    'language': {'type': 'keyword'},
                    'metadata': {'type': 'object', 'enabled': True},
                    'indexed_at': {'type': 'date'},
                },
            },
        }

        return await self._create_index(index_name, index_body, force_recreate)

    async def _create_index(
        self, index_name: str, index_body: dict, force_recreate: bool = False
    ) -> bool:
        """
        Internal helper to create an index with error handling.

        An existing index that holds core encoder vectors (its body carries ``_meta.space``) is
        kept when the stamp is the same, recreated when it is empty, and refused with
        :class:`CoreIndexEncoderMismatchError` otherwise.
        """
        try:
            exists = await self.client.indices.exists(index=index_name)

            if exists:
                if not force_recreate and not await self._must_recreate(index_name, index_body):
                    logger.info(f'Index already exists: {index_name}')
                    return True
                logger.info(f'Deleting existing index: {index_name}')
                await self.client.indices.delete(index=index_name)

            await self.client.indices.create(index=index_name, body=index_body)
            logger.info(f'Index created successfully: {index_name}')
            return True

        except RequestError as e:
            # Every API worker creates the indexes at startup, so losing the
            # create race to a sibling means the index exists: success.
            if e.error == 'resource_already_exists_exception':
                logger.info(f'Index already exists (created concurrently): {index_name}')
                return True
            logger.error(f'Failed to create index {index_name}: {e}')
            return False
        except OpenSearchException as e:
            logger.error(f'Failed to create index {index_name}: {e}')
            return False

    async def _must_recreate(self, index_name: str, index_body: dict) -> bool:
        """Whether an existing index is replaced: only an empty one of another stamp.

        Raises:
            CoreIndexEncoderMismatchError: it holds documents and carries another or no stamp.
        """
        expected = index_body.get('mappings', {}).get('_meta', {}).get('space')
        if expected is None:
            return False
        mapping = await self.client.indices.get_mapping(index=index_name)
        found = mapping[index_name]['mappings'].get('_meta', {}).get('space')
        if found == expected:
            return False
        documents = int((await self.client.count(index=index_name))['count'])
        refusal = stamp_mismatch(found, expected, self._core_spec().encoder, documents=documents)
        if refusal is not None:
            raise refusal
        return True
