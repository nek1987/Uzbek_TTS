# Uzbek TTS API - Deployment Guide

Production deployment guide for Uzbek TTS API, optimized for NVIDIA A40 GPU with Coolify.

## Table of Contents

- [Overview](#overview)
- [System Requirements](#system-requirements)
- [Deployment Options](#deployment-options)
- [Coolify Deployment](#coolify-deployment)
- [Local Development](#local-development)
- [Configuration](#configuration)
- [Performance Tuning](#performance-tuning)
- [Monitoring](#monitoring)
- [Troubleshooting](#troubleshooting)

---

## Overview

This deployment setup provides:

- **High Performance**: Optimized for NVIDIA A40 (48GB VRAM, Ampere architecture)
- **Production Ready**: Docker containerization with health checks
- **Scalable**: Easy deployment through Coolify
- **Monitored**: Built-in Prometheus metrics and GPU monitoring
- **Feature Complete**: Full TTS API with voice cloning, streaming, and batch processing

**Expected Performance on A40:**
- Single request latency: 0.5-1.5s for 10 seconds of audio
- Concurrent requests: 6-8 simultaneous generations
- GPU utilization: 60-75% (optimal balance)
- VRAM usage: 10-14GB (30% of A40)

---

## System Requirements

### Hardware

**Minimum:**
- GPU: NVIDIA GPU with 8GB+ VRAM
- RAM: 16GB system RAM
- Storage: 10GB free space

**Recommended (A40 Optimized):**
- GPU: NVIDIA A40 (48GB VRAM, Ampere)
- RAM: 32GB+ system RAM
- Storage: 20GB+ SSD

### Software

**Required:**
- **OS**: Ubuntu 20.04+ / Debian 11+ (other Linux distributions work)
- **Docker**: 20.10+
- **NVIDIA Docker Runtime**: Latest
- **NVIDIA Driver**: 525.60.13+ (CUDA 12.x compatible)
- **CUDA**: 12.1+ (included in Docker image)

**For Coolify:**
- Coolify v4.0+
- Git access to repository
- Docker Compose support

---

## Deployment Options

### Option 1: Coolify (Recommended for Production)

Best for:
- Production deployments
- Easy management and updates
- Zero-downtime deployments
- Automatic SSL certificates

See [Coolify Deployment](#coolify-deployment) section below.

### Option 2: Docker Compose (Manual)

Best for:
- Custom server setups
- Development/Testing
- Full control over configuration

```bash
# Clone repository
git clone <your-repo-url>
cd Uzbek_TTS

# Download model
python scripts/download_model.py

# Configure
cp .env.example .env
# Edit .env with your settings

# Build and run
docker-compose up -d
```

### Option 3: Local Development

Best for:
- Development
- Testing new features
- Debugging

```bash
# Install dependencies
pip install -r requirements.txt

# Download model
python scripts/download_model.py

# Configure
cp .env.example .env

# Run
python -m uvicorn api.main:app --reload
```

---

## Coolify Deployment

### Prerequisites

1. **Coolify Server with GPU Support**
   - Installed Coolify v4.0+
   - NVIDIA drivers installed
   - NVIDIA Container Toolkit configured

2. **Verify GPU Access**
   ```bash
   docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
   ```

### Step 1: Prepare Your Server

Install NVIDIA Container Toolkit (if not already installed):

```bash
# Add NVIDIA GPG key
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

# Add repository
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Install
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Configure Docker
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### Step 2: Setup in Coolify

1. **Create New Resource**
   - Go to Coolify Dashboard
   - Click "New Resource"
   - Select "Docker Compose"

2. **Configure Git Repository**
   - Repository URL: `<your-git-repo-url>`
   - Branch: `main` or your deployment branch
   - Build Pack: "Docker Compose"

3. **Docker Compose Configuration**

   Coolify will automatically detect the `docker-compose.yml` file in the repository.

4. **Environment Variables**

   In Coolify, add these environment variables (or use the UI to set them):

   ```env
   # Core Configuration
   MODEL_PATH=/app/models/UZ.safetensors
   VOCAB_PATH=/app/config/uz_vocab.txt
   CONFIG_PATH=/app/config/UZTTS_conf.yaml

   # A40 Optimized Settings
   DEVICE=cuda
   NUM_WORKERS=6
   ENABLE_TF32=true
   ENABLE_COMPILE=true
   NFE_STEPS=18
   CFG_STRENGTH=1.5

   # Cache
   CACHE_SIZE=1000

   # Limits
   MAX_QUEUE_SIZE=50
   MAX_BATCH_SIZE=8
   ```

5. **GPU Configuration**

   The `docker-compose.yml` already includes GPU configuration:
   ```yaml
   deploy:
     resources:
       reservations:
         devices:
           - driver: nvidia
             device_ids: ['0']
             capabilities: [gpu]
   ```

   Coolify will respect this configuration automatically.

6. **Volumes (Important!)**

   You need to download the model BEFORE first deployment:

   Option A: SSH into server and prepare:
   ```bash
   # On your Coolify server
   cd /path/to/coolify/data/applications/<your-app-id>
   mkdir -p models

   # Download model
   wget --no-check-certificate 'https://docs.google.com/uc?export=download&id=1RIqMhxux-RDT9RxbiMDKpYkJlE70Mq4A' -O models/UZ.safetensors
   ```

   Option B: Use init container (add to docker-compose.yml):
   ```yaml
   init:
     image: python:3.10-slim
     command: >
       sh -c "pip install gdown &&
              python -c 'import gdown; gdown.download(\"https://drive.google.com/uc?id=1RIqMhxux-RDT9RxbiMDKpYkJlE70Mq4A\", \"/models/UZ.safetensors\")'"
     volumes:
       - ./models:/models
   ```

7. **Deploy**
   - Click "Deploy"
   - Monitor logs for startup
   - Wait for "Server is ready!" message

8. **Verify Deployment**
   ```bash
   # Health check
   curl http://your-domain.com/health

   # GPU stats
   curl http://your-domain.com/gpu/stats
   ```

### Step 3: Configure Domain (Optional)

1. In Coolify, go to your application settings
2. Add custom domain
3. Enable SSL (automatic with Let's Encrypt)
4. Configure reverse proxy settings

---

## Local Development

### Setup

```bash
# Clone repository
git clone <repo-url>
cd Uzbek_TTS

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download model
python scripts/download_model.py

# Configure
cp .env.example .env
nano .env  # Edit configuration
```

### Run Development Server

```bash
# With auto-reload
python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Or use the convenience script
python api/main.py
```

### Run with Docker (Development)

```bash
# Build image
docker build -t uzbek-tts:dev .

# Run with GPU
docker run --gpus all -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/cache:/app/cache \
  uzbek-tts:dev
```

---

## Configuration

### Environment Variables

See `.env.example` for full configuration options. Key settings:

**GPU Optimization (A40):**
```env
DEVICE=cuda
NUM_WORKERS=6          # 6-8 optimal for A40
ENABLE_TF32=true       # 20-30% speedup on Ampere
ENABLE_COMPILE=true    # 15-25% additional speedup
```

**Inference Settings:**
```env
NFE_STEPS=18           # 18-20 for balanced speed/quality
CFG_STRENGTH=1.5       # 1.5 for faster generation
```

**Performance Presets:**

| Preset | NFE_STEPS | CFG_STRENGTH | Expected Latency | Quality |
|--------|-----------|--------------|------------------|---------|
| Maximum Quality | 32 | 2.0 | 2-3s / 10s audio | Excellent |
| **Balanced** ✅ | 18 | 1.5 | 1-1.5s / 10s audio | Good |
| Maximum Speed | 12 | 1.0 | 0.5-1s / 10s audio | Acceptable |

### Model Configuration

Model config is in `config/UZTTS_conf.yaml`. Key parameters:

```yaml
model:
  arch:
    dim: 1024
    depth: 22
    heads: 16
    ff_mult: 2
```

Don't modify unless you know what you're doing!

---

## Performance Tuning

### A40-Specific Optimizations

The deployment is pre-configured for A40, but you can tune further:

**1. Adjust Worker Count**
```env
NUM_WORKERS=6   # Start here
NUM_WORKERS=8   # If you want more throughput
NUM_WORKERS=4   # If you want lower VRAM usage
```

**2. NFE Steps vs. Speed**
- **NFE_STEPS=32**: Best quality, 2x slower
- **NFE_STEPS=18**: Recommended, good balance
- **NFE_STEPS=12**: Fastest, acceptable quality

**3. Cache Size**
```env
CACHE_SIZE=1000   # Good for most cases
CACHE_SIZE=2000   # If you have many different voices
CACHE_SIZE=500    # If memory is constrained
```

**4. Batch Processing**

For high throughput, use the batch endpoint:
```bash
curl -X POST http://localhost:8000/v1/tts/batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["Text 1", "Text 2", "Text 3"],
    "ref_audio_id": "voice1",
    "speed": 1.0
  }'
```

### Monitoring Performance

**Check GPU Utilization:**
```bash
# From API
curl http://localhost:8000/gpu/stats

# Directly
nvidia-smi -l 1
```

**Target Metrics:**
- GPU Utilization: 60-75%
- VRAM Usage: <16GB (out of 48GB)
- Temperature: <80°C
- Power: 150-200W

**Check API Performance:**
```bash
curl http://localhost:8000/stats
```

Returns:
- `total_generations`: Number of audio generations
- `avg_latency`: Average generation time
- `cache_hit_rate`: Cache effectiveness (aim for >80%)

---

## Monitoring

### Built-in Metrics

The API exposes Prometheus metrics on port 9090:

```bash
curl http://localhost:9090/metrics
```

### Grafana Dashboard (Optional)

Create a Grafana dashboard with these queries:

```promql
# Request latency
histogram_quantile(0.95, rate(tts_generation_duration_seconds_bucket[5m]))

# Cache hit rate
rate(tts_cache_hits_total[5m]) / rate(tts_cache_requests_total[5m])

# GPU utilization
nvidia_gpu_utilization_percent

# VRAM usage
nvidia_gpu_memory_used_mb / nvidia_gpu_memory_total_mb * 100
```

---

## Troubleshooting

### Common Issues

**1. GPU Not Detected**

```bash
# Check NVIDIA drivers
nvidia-smi

# Check Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi

# If fails, reinstall NVIDIA Container Toolkit
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

**2. Model Not Found**

```bash
# Download model
python scripts/download_model.py

# Or manually from:
# https://drive.google.com/file/d/1RIqMhxux-RDT9RxbiMDKpYkJlE70Mq4A/view

# Place in ./models/UZ.safetensors
```

**3. Out of Memory (CUDA OOM)**

Reduce worker count or cache size:
```env
NUM_WORKERS=4
CACHE_SIZE=500
```

**4. Slow Generation**

Check settings:
```env
ENABLE_TF32=true      # Must be true for A40
ENABLE_COMPILE=true   # Enable torch.compile()
NFE_STEPS=18          # Don't use 32
```

**5. Container Won't Start**

Check logs:
```bash
# Coolify: Check application logs in UI
# Docker Compose:
docker-compose logs -f uzbek-tts
```

Common causes:
- Model file missing
- Config file not found
- GPU not accessible

---

## API Usage Examples

See [API_DOCUMENTATION.md](./API_DOCUMENTATION.md) for complete API reference.

Quick examples:

**Upload Reference Audio:**
```bash
curl -X POST http://localhost:8000/v1/reference/upload \
  -F "audio_file=@voice.wav" \
  -F "ref_id=my_voice" \
  -F "ref_text=Salom dunyo"
```

**Generate Speech:**
```bash
curl -X POST http://localhost:8000/v1/tts/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Assalomu alaykum!",
    "ref_audio_id": "my_voice",
    "speed": 1.0
  }'
```

---

## Support

For issues and questions:
- Check troubleshooting section above
- Review logs
- Check GPU status with `nvidia-smi`
- Verify configuration in `.env`

---

## Next Steps

1. ✅ Deploy to Coolify following this guide
2. 📊 Set up monitoring (Prometheus + Grafana)
3. 🧪 Test API with your reference audio
4. 📈 Monitor performance and tune settings
5. 🚀 Scale as needed

Happy deploying! 🎉
