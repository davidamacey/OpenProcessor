"""Response models for the /embed endpoints."""

from pydantic import BaseModel, Field


class ImageEmbeddingResponse(BaseModel):
    """Response for image embedding endpoint."""

    embedding: list[float] = Field(
        ...,
        description='L2-normalized vector, as wide as the core encoder (set by OP_CORE_ENCODER)',
    )
    embedding_norm: float = Field(..., description='L2 norm (should be ~1.0)')
    encoder: str = Field(
        ..., description='Space of the vectors, e.g. pe_core_l14_336_v1 (from OP_CORE_ENCODER)'
    )
    status: str = Field(default='success')


class TextEmbeddingResponse(BaseModel):
    """Response for text embedding endpoint."""

    embedding: list[float] = Field(
        ...,
        description='L2-normalized vector, as wide as the core encoder (set by OP_CORE_ENCODER)',
    )
    embedding_norm: float = Field(..., description='L2 norm (should be ~1.0)')
    text: str = Field(..., description='Input text (echoed)')
    encoder: str = Field(
        ..., description='Space of the vectors, e.g. pe_core_l14_336_v1 (from OP_CORE_ENCODER)'
    )
    status: str = Field(default='success')


class BatchEmbeddingResult(BaseModel):
    """Single result in batch embedding response."""

    index: int = Field(..., description='Index in batch')
    filename: str = Field(..., description='Original filename')
    embedding: list[float] = Field(
        ...,
        description='L2-normalized vector, as wide as the core encoder (set by OP_CORE_ENCODER)',
    )
    embedding_norm: float = Field(..., description='L2 norm (should be ~1.0)')
    status: str = Field(default='success')
    error: str | None = Field(default=None, description='Error message if failed')


class BatchEmbeddingResponse(BaseModel):
    """Response for batch embedding endpoint."""

    total: int = Field(..., description='Total images submitted')
    successful: int = Field(..., description='Successfully processed images')
    failed: int = Field(..., description='Failed images count')
    results: list[BatchEmbeddingResult] = Field(default_factory=list)
    encoder: str = Field(
        ..., description='Space of the vectors, e.g. pe_core_l14_336_v1 (from OP_CORE_ENCODER)'
    )
    status: str = Field(default='success')


class BoxEmbedding(BaseModel):
    """Embedding for a single bounding box crop."""

    box: list[float] = Field(..., description='Bounding box [x1, y1, x2, y2] normalized [0,1]')
    embedding: list[float] = Field(
        ...,
        description='L2-normalized vector, as wide as the core encoder (set by OP_CORE_ENCODER)',
    )


class BoxEmbeddingsResponse(BaseModel):
    """Response for box embeddings endpoint."""

    boxes: list[BoxEmbedding] = Field(default_factory=list)
    num_boxes: int = Field(..., description='Number of boxes processed')
    encoder: str = Field(
        ..., description='Space of the crop vectors, e.g. pe_core_l14_336_v1 (from OP_CORE_ENCODER)'
    )
    status: str = Field(default='success')
