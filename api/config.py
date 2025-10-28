"""
Configuration management for TTS API
"""

import os
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings with environment variable support"""

    # Application
    app_name: str = Field(default="Uzbek TTS API", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    debug: bool = Field(default=False, description="Debug mode")

    # Server
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, description="Server port")
    workers: int = Field(default=1, description="Number of Uvicorn workers")

    # Model paths
    model_path: str = Field(
        default="./models/UZ.safetensors",
        description="Path to model checkpoint"
    )
    vocab_path: str = Field(
        default="./config/uz_vocab.txt",
        description="Path to vocabulary file"
    )
    config_path: str = Field(
        default="./config/UZTTS_conf.yaml",
        description="Path to model config"
    )

    # GPU Configuration
    device: str = Field(default="auto", description="Device (auto/cuda/cpu)")
    num_workers: int = Field(default=6, description="Number of parallel workers for A40")
    enable_tf32: bool = Field(default=True, description="Enable TF32 for Ampere GPUs")
    enable_compile: bool = Field(default=True, description="Enable torch.compile()")

    # Inference Configuration
    nfe_steps: int = Field(default=18, description="NFE steps (18-20 optimal)")
    cfg_strength: float = Field(default=1.5, description="CFG strength (1.5 optimal)")
    target_rms: float = Field(default=0.1, description="Target RMS normalization")
    default_speed: float = Field(default=1.0, description="Default speech speed")

    # Cache Configuration
    cache_size: int = Field(default=1000, description="LRU cache size for references")
    cache_dir: str = Field(default="./cache", description="Cache directory")
    enable_cache: bool = Field(default=True, description="Enable caching")

    # Request Queue Configuration
    max_queue_size: int = Field(default=50, description="Maximum queue size")
    queue_timeout: int = Field(default=300, description="Queue timeout in seconds")

    # Redis Configuration (optional, for distributed queue)
    redis_url: Optional[str] = Field(default=None, description="Redis URL")
    use_redis: bool = Field(default=False, description="Use Redis for queue")

    # API Limits
    max_text_length: int = Field(default=5000, description="Maximum text length")
    max_audio_duration: int = Field(default=300, description="Max audio duration in seconds")
    max_batch_size: int = Field(default=8, description="Maximum batch size")

    # CORS
    cors_origins: list = Field(
        default=["*"],
        description="CORS allowed origins"
    )

    # Monitoring
    enable_metrics: bool = Field(default=True, description="Enable Prometheus metrics")
    metrics_port: int = Field(default=9090, description="Metrics port")

    # Logging
    log_level: str = Field(default="INFO", description="Log level")
    log_dir: str = Field(default="./logs", description="Log directory")

    # Upload
    upload_dir: str = Field(default="./uploads", description="Upload directory")
    max_upload_size: int = Field(default=10 * 1024 * 1024, description="Max upload size (10MB)")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get settings instance"""
    return settings


def validate_paths():
    """Validate and create required directories"""
    dirs_to_create = [
        settings.cache_dir,
        settings.log_dir,
        settings.upload_dir,
        os.path.dirname(settings.model_path),
    ]

    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)

    # Check if model exists
    if not os.path.exists(settings.model_path):
        print(f"WARNING: Model not found at {settings.model_path}")
        print("Please download the model using: python scripts/download_model.py")

    if not os.path.exists(settings.vocab_path):
        raise FileNotFoundError(f"Vocabulary file not found: {settings.vocab_path}")

    if not os.path.exists(settings.config_path):
        raise FileNotFoundError(f"Config file not found: {settings.config_path}")


# Validate on import
try:
    validate_paths()
except Exception as e:
    print(f"Configuration validation warning: {e}")
