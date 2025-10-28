"""
Pydantic models for API requests and responses
"""

from typing import Optional, List
from pydantic import BaseModel, Field, validator


class TTSRequest(BaseModel):
    """Request model for TTS generation"""

    text: str = Field(..., description="Text to synthesize", min_length=1, max_length=5000)
    ref_audio_id: str = Field(..., description="Reference audio ID")
    speed: Optional[float] = Field(default=1.0, description="Speech speed", ge=0.5, le=2.0)

    @validator('text')
    def validate_text(cls, v):
        if not v.strip():
            raise ValueError('Text cannot be empty or whitespace only')
        return v.strip()


class TTSBatchRequest(BaseModel):
    """Request model for batch TTS generation"""

    texts: List[str] = Field(..., description="List of texts to synthesize", min_items=1, max_items=8)
    ref_audio_id: str = Field(..., description="Reference audio ID")
    speed: Optional[float] = Field(default=1.0, description="Speech speed", ge=0.5, le=2.0)

    @validator('texts')
    def validate_texts(cls, v):
        cleaned = [text.strip() for text in v if text.strip()]
        if not cleaned:
            raise ValueError('All texts cannot be empty')
        return cleaned


class ReferenceAudioUpload(BaseModel):
    """Metadata for reference audio upload"""

    ref_id: str = Field(..., description="Unique reference audio ID")
    ref_text: str = Field(..., description="Reference text transcription")
    description: Optional[str] = Field(default="", description="Optional description")


class ReferenceAudioInfo(BaseModel):
    """Information about a reference audio"""

    ref_id: str = Field(..., description="Reference audio ID")
    ref_text: str = Field(..., description="Reference text")
    description: str = Field(default="", description="Description")
    duration: Optional[float] = Field(default=None, description="Audio duration in seconds")
    sample_rate: Optional[int] = Field(default=None, description="Sample rate")
    created_at: Optional[str] = Field(default=None, description="Upload timestamp")


class TTSResponse(BaseModel):
    """Response model for TTS generation"""

    success: bool = Field(..., description="Whether generation was successful")
    audio_url: Optional[str] = Field(default=None, description="URL to generated audio")
    audio_base64: Optional[str] = Field(default=None, description="Base64 encoded audio")
    duration: Optional[float] = Field(default=None, description="Generated audio duration")
    latency: Optional[float] = Field(default=None, description="Generation latency in seconds")
    message: Optional[str] = Field(default=None, description="Status message")


class TTSBatchResponse(BaseModel):
    """Response model for batch TTS generation"""

    success: bool = Field(..., description="Whether batch generation was successful")
    results: List[TTSResponse] = Field(..., description="List of generation results")
    total_latency: Optional[float] = Field(default=None, description="Total batch latency")


class HealthResponse(BaseModel):
    """Health check response"""

    status: str = Field(..., description="Service status")
    gpu_available: bool = Field(..., description="GPU availability")
    model_loaded: bool = Field(..., description="Model load status")
    cache_size: Optional[int] = Field(default=None, description="Current cache size")
    uptime: Optional[float] = Field(default=None, description="Service uptime in seconds")


class StatsResponse(BaseModel):
    """Performance statistics response"""

    total_generations: int = Field(..., description="Total number of generations")
    cache_hits: int = Field(..., description="Cache hit count")
    cache_misses: int = Field(..., description="Cache miss count")
    cache_hit_rate: float = Field(..., description="Cache hit rate")
    avg_latency: float = Field(..., description="Average latency in seconds")
    cache_size: int = Field(..., description="Current cache size")


class GPUStatsResponse(BaseModel):
    """GPU statistics response"""

    gpu_name: Optional[str] = Field(default=None, description="GPU name")
    gpu_utilization: Optional[float] = Field(default=None, description="GPU utilization %")
    memory_used: Optional[float] = Field(default=None, description="GPU memory used (MB)")
    memory_total: Optional[float] = Field(default=None, description="GPU memory total (MB)")
    memory_utilization: Optional[float] = Field(default=None, description="Memory utilization %")
    temperature: Optional[float] = Field(default=None, description="GPU temperature (°C)")
    power_usage: Optional[float] = Field(default=None, description="Power usage (W)")


class ErrorResponse(BaseModel):
    """Error response"""

    success: bool = Field(default=False, description="Always False for errors")
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(default=None, description="Detailed error information")
