# Uzbek TTS API - Quick Start Guide

Get your Uzbek TTS API running in minutes!

## Prerequisites

- NVIDIA A40 GPU (or compatible)
- Docker + NVIDIA Container Toolkit
- Git

## 🚀 Quick Start (3 Steps)

### Step 1: Download Model

```bash
# Install dependencies
pip install gdown

# Download model (~1.5GB)
python scripts/download_model.py
```

### Step 2: Configure

```bash
# Copy environment template
cp .env.example .env

# (Optional) Edit configuration
nano .env
```

Default settings are optimized for A40!

### Step 3: Run

```bash
# Build and start
docker-compose up -d

# Check logs
docker-compose logs -f
```

Wait for "Server is ready!" message.

## ✅ Verify Installation

```bash
# Health check
curl http://localhost:8000/health

# GPU check
curl http://localhost:8000/gpu/stats
```

Expected response:
```json
{
  "status": "healthy",
  "gpu_available": true,
  "model_loaded": true
}
```

## 🎯 First TTS Generation

### 1. Upload Reference Audio

```bash
curl -X POST http://localhost:8000/v1/reference/upload \
  -F "audio_file=@test_data/test_erkak.wav" \
  -F "ref_id=test_voice" \
  -F "ref_text=Jizzax kollejlarida infraqizil aniqlagichli turniketlar o'rnatilmoqda."
```

### 2. Generate Speech

```bash
curl -X POST http://localhost:8000/v1/tts/generate/file \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Assalomu alaykum! Bu Uzbek TTS API test qilish uchun yaratilgan ovoz.",
    "ref_audio_id": "test_voice"
  }' \
  --output generated.wav
```

### 3. Listen!

```bash
# Linux
aplay generated.wav

# macOS
afplay generated.wav

# Windows
start generated.wav
```

## 📚 Next Steps

1. **Explore API**: Visit http://localhost:8000/docs
2. **Read Documentation**:
   - Deployment Guide: [README_DEPLOYMENT.md](./README_DEPLOYMENT.md)
   - API Reference: [API_DOCUMENTATION.md](./API_DOCUMENTATION.md)
3. **Deploy to Coolify**: Follow [Coolify section](./README_DEPLOYMENT.md#coolify-deployment)

## 🎨 Example Use Cases

**Voice Cloning:**
```bash
# Upload your own voice
curl -X POST http://localhost:8000/v1/reference/upload \
  -F "audio_file=@my_voice.wav" \
  -F "ref_id=my_voice" \
  -F "ref_text=<transcription of your audio>"

# Generate with your voice
curl -X POST http://localhost:8000/v1/tts/generate/file \
  -H "Content-Type: application/json" \
  -d '{"text": "Any uzbek text here", "ref_audio_id": "my_voice"}' \
  --output my_generated.wav
```

**Batch Processing:**
```bash
curl -X POST http://localhost:8000/v1/tts/batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["Birinchi gap", "Ikkinchi gap", "Uchinchi gap"],
    "ref_audio_id": "my_voice"
  }'
```

## ⚡ Performance on A40

With default settings (NFE=18, CFG=1.5):
- **Latency**: 1-1.5s for 10s audio
- **Throughput**: 6-8 concurrent requests
- **GPU Usage**: ~65% (optimal)
- **VRAM**: ~12GB / 48GB (25%)

## 🐛 Troubleshooting

**Problem: GPU not detected**
```bash
# Check GPU
nvidia-smi

# Check Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

**Problem: Model not found**
```bash
# Re-download
python scripts/download_model.py --force
```

**Problem: Slow generation**
```bash
# Check settings in .env
ENABLE_TF32=true
ENABLE_COMPILE=true
NFE_STEPS=18  # Not 32!
```

**Problem: Out of memory**
```bash
# Reduce in .env
NUM_WORKERS=4
CACHE_SIZE=500
```

## 📊 Monitoring

```bash
# Check stats
curl http://localhost:8000/stats

# Check GPU
curl http://localhost:8000/gpu/stats

# Watch logs
docker-compose logs -f
```

## 🛑 Stop Service

```bash
docker-compose down
```

## 📖 Full Documentation

- **Deployment**: [README_DEPLOYMENT.md](./README_DEPLOYMENT.md)
- **API Reference**: [API_DOCUMENTATION.md](./API_DOCUMENTATION.md)
- **Configuration**: See `.env.example`

---

Happy TTS! 🎉

For questions or issues, check the troubleshooting section in [README_DEPLOYMENT.md](./README_DEPLOYMENT.md).
