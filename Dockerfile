# Multi-stage Dockerfile for Uzbek TTS API
# Optimized for NVIDIA A40 GPU with CUDA 12.1

# =============================================================================
# Stage 1: Base image with CUDA and Python
# =============================================================================
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04 AS base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    wget \
    curl \
    ca-certificates \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Update alternatives to use python3.10
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# =============================================================================
# Stage 2: Dependencies installation
# =============================================================================
FROM base AS dependencies

WORKDIR /tmp

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# =============================================================================
# Stage 3: Application
# =============================================================================
FROM base AS application

# Set working directory
WORKDIR /app

# Copy Python packages from dependencies stage
COPY --from=dependencies /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages
COPY --from=dependencies /usr/local/bin /usr/local/bin

# Create necessary directories
RUN mkdir -p /app/models \
    /app/cache \
    /app/logs \
    /app/uploads \
    /app/config

# Copy application code
COPY api/ /app/api/
COPY services/ /app/services/
COPY monitoring/ /app/monitoring/
COPY scripts/ /app/scripts/
COPY uz_tts/ /app/uz_tts/
COPY config/ /app/config/
COPY requirements.txt /app/

# Copy main files
COPY tts.py /app/
COPY main.py /app/

# Set permissions
RUN chmod +x /app/scripts/*.py || true

# Create non-root user for security
RUN useradd -m -u 1000 ttsuser && \
    chown -R ttsuser:ttsuser /app

# Switch to non-root user
USER ttsuser

# Expose ports
EXPOSE 8000 9090

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
