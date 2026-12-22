"""Request and response bodies of the model administration routes (status, export, test)."""

from pydantic import BaseModel, Field

from src.schemas.models import ExportStatus


class ModelStatusResponse(BaseModel):
    """Response for model status query."""

    name: str = Field(description='Model name')
    exists: bool = Field(description='Whether model files exist')
    pytorch_model: bool = Field(description='Whether .pt file exists in pytorch_models/')
    served: bool = Field(description="Whether the frame engine's model repository holds the model")
    frame_engine_status: str | None = Field(
        default=None, description='Frame engine model state (READY, LOADING, UNAVAILABLE)'
    )
    export_status: ExportStatus | None = Field(
        default=None, description='Current export status if exporting'
    )
    export_task_id: str | None = Field(default=None, description='Export task ID if exporting')
    num_classes: int | None = Field(default=None, description='Number of classes in model')
    file_size_mb: float | None = Field(default=None, description='PyTorch model file size in MB')


class TestInferenceResponse(BaseModel):
    """Response for test inference."""

    model_name: str
    backend: str = Field(description='Inference backend (frame-engine)')
    num_detections: int
    detections: list[dict]
    image: dict = Field(description='Image dimensions (height, width)')
    inference_time_ms: float


class ExportRequest(BaseModel):
    """Request body for model export."""

    max_batch: int = Field(
        default=32,
        ge=1,
        le=128,
        description="The model's max_batch_size in its config: the most images the engine runs together",
    )
    auto_load: bool = Field(
        default=True,
        description='Load the model into the frame engine once it is placed',
    )
