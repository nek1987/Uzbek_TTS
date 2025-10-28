"""
FastAPI Server for Uzbek TTS
Optimized for NVIDIA A40 GPU
"""

import os
import time
import base64
import io
import tempfile
from typing import Optional
from datetime import datetime

import torch
import torchaudio
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import Response, FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

# Import configurations and models
from api.config import settings
from api.models import (
    TTSRequest, TTSResponse,
    TTSBatchRequest, TTSBatchResponse,
    ReferenceAudioUpload, ReferenceAudioInfo,
    HealthResponse, StatsResponse, GPUStatsResponse,
    ErrorResponse
)

# Import services
from services.tts_service import OptimizedTTSService
from services.reference_manager import ReferenceAudioManager

# Import model configuration
from uz_tts.model.backbones.dit import DiT
from omegaconf import OmegaConf

# Global variables
tts_service: Optional[OptimizedTTSService] = None
ref_manager: Optional[ReferenceAudioManager] = None
startup_time: float = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown"""
    global tts_service, ref_manager, startup_time

    # Startup
    print("=" * 60)
    print("Starting Uzbek TTS API Server")
    print("=" * 60)

    startup_time = time.time()

    # Initialize reference manager
    print("[Startup] Initializing reference manager...")
    ref_manager = ReferenceAudioManager(storage_dir=settings.upload_dir)

    # Load model config
    print(f"[Startup] Loading model config from {settings.config_path}")
    model_cfg = OmegaConf.load(settings.config_path)

    # Initialize TTS service
    print("[Startup] Initializing TTS service...")
    tts_service = OptimizedTTSService(
        model_cls=DiT,
        model_cfg=model_cfg,
        ckpt_path=settings.model_path,
        vocab_path=settings.vocab_path,
        device=settings.device,
        enable_tf32=settings.enable_tf32,
        enable_compile=settings.enable_compile,
        cache_size=settings.cache_size,
        nfe_step=settings.nfe_steps,
        cfg_strength=settings.cfg_strength,
    )

    print("=" * 60)
    print("Server is ready!")
    print(f"Model: {settings.model_path}")
    print(f"Device: {settings.device}")
    print(f"Workers: {settings.num_workers}")
    print(f"Cache size: {settings.cache_size}")
    print(f"NFE steps: {settings.nfe_steps}")
    print(f"CFG strength: {settings.cfg_strength}")
    print("=" * 60)

    yield

    # Shutdown
    print("[Shutdown] Cleaning up resources...")
    if tts_service:
        tts_service.clear_cache()
    print("[Shutdown] Server stopped")


# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="High-performance Text-to-Speech API for Uzbek language, optimized for NVIDIA A40 GPU",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Health and Monitoring Endpoints
# ============================================================================

@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    gpu_available = torch.cuda.is_available()
    model_loaded = tts_service is not None and tts_service._initialized

    return HealthResponse(
        status="healthy" if model_loaded else "initializing",
        gpu_available=gpu_available,
        model_loaded=model_loaded,
        cache_size=len(tts_service.ref_audio_cache.cache) if tts_service else 0,
        uptime=time.time() - startup_time
    )


@app.get("/stats", response_model=StatsResponse)
async def get_stats():
    """Get performance statistics"""
    if not tts_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    stats = tts_service.get_stats()
    return StatsResponse(**stats)


@app.get("/gpu/stats", response_model=GPUStatsResponse)
async def get_gpu_stats():
    """Get GPU statistics"""
    if not torch.cuda.is_available():
        return GPUStatsResponse(
            gpu_name="No GPU available"
        )

    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        gpu_name = pynvml.nvmlDeviceGetName(handle)
        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
        memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        temperature = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        power_usage = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # Convert to W

        pynvml.nvmlShutdown()

        return GPUStatsResponse(
            gpu_name=gpu_name,
            gpu_utilization=float(utilization.gpu),
            memory_used=float(memory_info.used / 1024 / 1024),
            memory_total=float(memory_info.total / 1024 / 1024),
            memory_utilization=float(memory_info.used / memory_info.total * 100),
            temperature=float(temperature),
            power_usage=float(power_usage)
        )
    except Exception as e:
        # Fallback to basic PyTorch stats
        if torch.cuda.is_available():
            return GPUStatsResponse(
                gpu_name=torch.cuda.get_device_name(0),
                memory_used=float(torch.cuda.memory_allocated(0) / 1024 / 1024),
                memory_total=float(torch.cuda.get_device_properties(0).total_memory / 1024 / 1024)
            )
        return GPUStatsResponse(gpu_name=f"Error: {str(e)}")


# ============================================================================
# Reference Audio Management Endpoints
# ============================================================================

@app.post("/v1/reference/upload", response_model=ReferenceAudioInfo)
async def upload_reference_audio(
    audio_file: UploadFile = File(...),
    ref_id: str = Form(...),
    ref_text: str = Form(...),
    description: str = Form("")
):
    """Upload a reference audio file"""
    if not ref_manager or not tts_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    # Check if reference already exists
    if ref_manager.exists(ref_id):
        raise HTTPException(status_code=400, detail=f"Reference ID '{ref_id}' already exists")

    # Validate file
    if not audio_file.content_type.startswith("audio/"):
        raise HTTPException(status_code=400, detail="File must be an audio file")

    # Save audio file
    file_extension = os.path.splitext(audio_file.filename)[1] or ".wav"
    audio_path = os.path.join(settings.upload_dir, f"{ref_id}{file_extension}")

    try:
        # Save uploaded file
        content = await audio_file.read()
        with open(audio_path, "wb") as f:
            f.write(content)

        # Get audio info
        audio_info = torchaudio.info(audio_path)
        duration = audio_info.num_frames / audio_info.sample_rate
        sample_rate = audio_info.sample_rate

        # Add to reference manager
        ref_manager.add_reference(
            ref_id=ref_id,
            audio_path=audio_path,
            ref_text=ref_text,
            description=description,
            duration=duration,
            sample_rate=sample_rate
        )

        # Preprocess and cache
        tts_service.preprocess_reference_audio(
            audio_path=audio_path,
            ref_text=ref_text,
            cache_key=ref_id
        )

        return ReferenceAudioInfo(
            ref_id=ref_id,
            ref_text=ref_text,
            description=description,
            duration=duration,
            sample_rate=sample_rate,
            created_at=datetime.now().isoformat()
        )

    except Exception as e:
        # Cleanup on error
        if os.path.exists(audio_path):
            os.remove(audio_path)
        raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")


@app.get("/v1/reference/list", response_model=List[ReferenceAudioInfo])
async def list_references():
    """List all uploaded reference audio files"""
    if not ref_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    references = ref_manager.list_references()
    return [ReferenceAudioInfo(**ref) for ref in references]


@app.get("/v1/reference/{ref_id}", response_model=ReferenceAudioInfo)
async def get_reference_info(ref_id: str):
    """Get information about a specific reference"""
    if not ref_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    ref = ref_manager.get_reference(ref_id)
    if not ref:
        raise HTTPException(status_code=404, detail=f"Reference '{ref_id}' not found")

    return ReferenceAudioInfo(**ref)


@app.delete("/v1/reference/{ref_id}")
async def delete_reference(ref_id: str):
    """Delete a reference audio"""
    if not ref_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    success = ref_manager.delete_reference(ref_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Reference '{ref_id}' not found")

    return {"success": True, "message": f"Reference '{ref_id}' deleted"}


# ============================================================================
# TTS Generation Endpoints
# ============================================================================

@app.post("/v1/tts/generate", response_model=TTSResponse)
async def generate_tts(request: TTSRequest):
    """Generate speech from text"""
    if not tts_service or not ref_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    # Get reference
    ref = ref_manager.get_reference(request.ref_audio_id)
    if not ref:
        raise HTTPException(status_code=404, detail=f"Reference '{request.ref_audio_id}' not found")

    try:
        start_time = time.time()

        # Get preprocessed reference audio
        ref_audio, ref_text = tts_service.preprocess_reference_audio(
            audio_path=ref["audio_path"],
            ref_text=ref["ref_text"],
            cache_key=request.ref_audio_id
        )

        # Generate speech
        audio_array, sample_rate = tts_service.generate(
            text=request.text,
            ref_audio=ref_audio,
            ref_text=ref_text,
            speed=request.speed,
            return_numpy=True
        )

        latency = time.time() - start_time
        duration = len(audio_array) / sample_rate

        # Convert to base64
        audio_bytes = io.BytesIO()
        audio_tensor = torch.from_numpy(audio_array).unsqueeze(0)
        torchaudio.save(audio_bytes, audio_tensor, sample_rate, format="wav")
        audio_bytes.seek(0)
        audio_base64 = base64.b64encode(audio_bytes.read()).decode('utf-8')

        return TTSResponse(
            success=True,
            audio_base64=audio_base64,
            duration=duration,
            latency=latency,
            message="Generation successful"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation error: {str(e)}")


@app.post("/v1/tts/generate/file")
async def generate_tts_file(request: TTSRequest):
    """Generate speech and return as audio file"""
    if not tts_service or not ref_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    # Get reference
    ref = ref_manager.get_reference(request.ref_audio_id)
    if not ref:
        raise HTTPException(status_code=404, detail=f"Reference '{request.ref_audio_id}' not found")

    try:
        # Get preprocessed reference audio
        ref_audio, ref_text = tts_service.preprocess_reference_audio(
            audio_path=ref["audio_path"],
            ref_text=ref["ref_text"],
            cache_key=request.ref_audio_id
        )

        # Generate speech
        audio_array, sample_rate = tts_service.generate(
            text=request.text,
            ref_audio=ref_audio,
            ref_text=ref_text,
            speed=request.speed,
            return_numpy=True
        )

        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            audio_tensor = torch.from_numpy(audio_array).unsqueeze(0)
            torchaudio.save(tmp_file.name, audio_tensor, sample_rate)
            return FileResponse(
                tmp_file.name,
                media_type="audio/wav",
                filename="generated_speech.wav"
            )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation error: {str(e)}")


@app.post("/v1/tts/batch", response_model=TTSBatchResponse)
async def generate_tts_batch(request: TTSBatchRequest):
    """Generate speech for multiple texts (batch processing)"""
    if not tts_service or not ref_manager:
        raise HTTPException(status_code=503, detail="Service not initialized")

    # Get reference
    ref = ref_manager.get_reference(request.ref_audio_id)
    if not ref:
        raise HTTPException(status_code=404, detail=f"Reference '{request.ref_audio_id}' not found")

    try:
        start_time = time.time()

        # Get preprocessed reference audio
        ref_audio, ref_text = tts_service.preprocess_reference_audio(
            audio_path=ref["audio_path"],
            ref_text=ref["ref_text"],
            cache_key=request.ref_audio_id
        )

        # Generate for all texts
        results = []
        for text in request.texts:
            try:
                text_start = time.time()

                audio_array, sample_rate = tts_service.generate(
                    text=text,
                    ref_audio=ref_audio,
                    ref_text=ref_text,
                    speed=request.speed,
                    return_numpy=True
                )

                text_latency = time.time() - text_start
                duration = len(audio_array) / sample_rate

                # Convert to base64
                audio_bytes = io.BytesIO()
                audio_tensor = torch.from_numpy(audio_array).unsqueeze(0)
                torchaudio.save(audio_bytes, audio_tensor, sample_rate, format="wav")
                audio_bytes.seek(0)
                audio_base64 = base64.b64encode(audio_bytes.read()).decode('utf-8')

                results.append(TTSResponse(
                    success=True,
                    audio_base64=audio_base64,
                    duration=duration,
                    latency=text_latency,
                    message="Generation successful"
                ))

            except Exception as e:
                results.append(TTSResponse(
                    success=False,
                    message=f"Error: {str(e)}"
                ))

        total_latency = time.time() - start_time

        return TTSBatchResponse(
            success=True,
            results=results,
            total_latency=total_latency
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch generation error: {str(e)}")


# ============================================================================
# Cache Management
# ============================================================================

@app.post("/v1/cache/clear")
async def clear_cache():
    """Clear all caches"""
    if not tts_service:
        raise HTTPException(status_code=503, detail="Service not initialized")

    tts_service.clear_cache()
    return {"success": True, "message": "Cache cleared"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=settings.host,
        port=settings.port,
        workers=settings.workers,
        reload=settings.debug
    )
