"""
FastAPI Inference Microservice for Skeleton-based Action Recognition

Production-ready features:
- Async endpoints
- Request validation with Pydantic
- Health checks
- Model caching
- Proper error handling
- CORS configuration
- Logging
"""

import os
import sys
import json
import logging
import time
from pathlib import Path
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager

import numpy as np
import torch
import cv2
import mediapipe as mp
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

# Add skeleton-v3 to path (relative to final/ directory)
SKELETON_V3_PATH = Path(__file__).parent.parent.parent / 'skeleton-v3'
sys.path.insert(0, str(SKELETON_V3_PATH))

from models import get_model, count_parameters, MODELS

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# =============================================================================
# Configuration
# =============================================================================

class Config:
    CHECKPOINT_BASE = SKELETON_V3_PATH
    UPLOAD_DIR = Path(__file__).parent / 'uploads'
    SKELETON_CACHE_DIR = SKELETON_V3_PATH / 'skeleton_cache_new'
    KTH_CLASSES = ['boxing', 'handclapping', 'handwaving', 'jogging', 'running', 'walking']
    ALLOWED_ORIGINS = os.getenv('ALLOWED_ORIGINS', 'http://localhost:3000,http://localhost:5001').split(',')

Config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Global State
# =============================================================================

class AppState:
    device: torch.device = None
    current_model: torch.nn.Module = None
    current_config: Dict[str, Any] = {'name': 'minimal_se', 'frames': 64, 'normalize': True}
    model_cache: Dict[str, torch.nn.Module] = {}
    skeleton_extractor = None

state = AppState()

# =============================================================================
# Pydantic Models
# =============================================================================

class ModelConfigRequest(BaseModel):
    """Configuration for selecting and loading a model."""
    model: str = Field(..., description="Model architecture name", examples=["advanced_residual"])
    frames: int = Field(..., description="Number of frames (32 or 64)", ge=32, le=64, examples=[64])
    normalize: bool = Field(..., description="Apply anatomical normalization", examples=[True])

class PredictRequest(BaseModel):
    """Request body for video prediction."""
    video_path: str = Field(..., description="Path to video file", examples=["/app/uploads/video.mp4"])

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status", examples=["healthy"])
    model_loaded: bool = Field(..., description="Whether a model is loaded")
    current_config: Optional[Dict[str, Any]] = Field(None, description="Current model configuration")
    device: str = Field(..., description="Compute device (cuda/cpu)")

class ModelInfoResponse(BaseModel):
    """Model information response."""
    config: Dict[str, Any] = Field(..., description="Current model configuration")
    num_params: int = Field(..., description="Number of model parameters")
    results: Optional[Dict[str, Any]] = Field(None, description="Training results and metrics")
    device: str = Field(..., description="Compute device")
    classes: list = Field(..., description="Action class names")

class PredictionResponse(BaseModel):
    """Prediction result response."""
    predicted_class: str = Field(..., description="Predicted action class", examples=["boxing"])
    predicted_probability: float = Field(..., description="Confidence score", ge=0, le=1)
    all_probabilities: Dict[str, float] = Field(..., description="Probabilities for all classes")
    used_config: Dict[str, Any] = Field(..., description="Model configuration used")

class ModelSwitchResponse(BaseModel):
    """Response after switching models."""
    success: bool = Field(..., description="Whether switch was successful")
    config: Dict[str, Any] = Field(..., description="New model configuration")
    info: Optional[Dict[str, Any]] = Field(None, description="Model training info and metrics")

# =============================================================================
# MediaPipe to OpenPose Mapping
# =============================================================================

MEDIAPIPE_TO_OPENPOSE = {
    0: 0, 2: 12, 3: 14, 4: 16, 5: 11, 6: 13, 7: 15,
    8: 24, 9: 26, 10: 28, 11: 23, 12: 25, 13: 27,
    14: 5, 15: 2, 16: 8, 17: 7,
}

def mediapipe_to_openpose(mp_landmarks, img_width, img_height):
    """Convert MediaPipe 33 keypoints to OpenPose 18 keypoints."""
    openpose = np.zeros((18, 2), dtype=np.float32)
    if mp_landmarks is None:
        return openpose

    mp_coords = np.array([
        [lm.x * img_width, lm.y * img_height]
        for lm in mp_landmarks.landmark
    ])

    for op_idx, mp_idx in MEDIAPIPE_TO_OPENPOSE.items():
        openpose[op_idx] = mp_coords[mp_idx]

    # Neck = midpoint of shoulders
    openpose[1] = (mp_coords[11] + mp_coords[12]) / 2
    return openpose

# =============================================================================
# Skeleton Extraction
# =============================================================================

class SkeletonExtractor:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def extract_video_skeleton(self, video_path: str, num_frames: int = 64):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if total_frames == 0:
            cap.release()
            return np.zeros((num_frames, 18, 2), dtype=np.float32)

        if total_frames >= num_frames:
            frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        else:
            frame_indices = np.arange(num_frames) % total_frames

        skeletons = []
        current_frame = 0
        sample_idx = 0

        while cap.isOpened() and sample_idx < num_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if current_frame == frame_indices[sample_idx]:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.pose.process(rgb_frame)

                skeleton = mediapipe_to_openpose(
                    results.pose_landmarks if results.pose_landmarks else None,
                    width, height
                )
                skeletons.append(skeleton)
                sample_idx += 1

                while sample_idx < num_frames and frame_indices[sample_idx] == current_frame:
                    skeletons.append(skeleton)
                    sample_idx += 1

            current_frame += 1

        cap.release()

        while len(skeletons) < num_frames:
            skeletons.append(skeletons[-1] if skeletons else np.zeros((18, 2)))

        return np.array(skeletons, dtype=np.float32)

    def close(self):
        self.pose.close()

# =============================================================================
# Skeleton Cache Lookup (for KTH dataset videos)
# =============================================================================

import re

def extract_kth_video_id(filename: str) -> Optional[tuple]:
    """
    Extract KTH video identifier from filename.
    Pattern: person{XX}_{class}_d{X}_uncomp.{ext}
    Returns: (class_name, base_name) or None if not KTH format
    """
    base = Path(filename).stem

    # Remove upload suffixes: UUID (_a1b2c3d4) and timestamp (_1234567890123)
    # e.g., person01_boxing_d1_uncomp_551319f5_1765240875086 -> person01_boxing_d1_uncomp
    base = re.sub(r'_[a-f0-9]{8}_\d+$', '', base)  # UUID + timestamp
    base = re.sub(r'_[a-f0-9]{8}$', '', base)       # Just UUID (fallback)
    base = re.sub(r'_\d{10,}$', '', base)           # Just timestamp (fallback)

    # Match KTH pattern
    match = re.match(r'(person\d+)_(\w+)_(d\d+)_uncomp', base)
    if match:
        person, action, scenario = match.groups()
        if action in Config.KTH_CLASSES:
            cache_name = f"{person}_{action}_{scenario}_uncomp"
            logger.debug(f"Extracted KTH ID: {filename} -> {cache_name}")
            return (action, cache_name)
    return None

def load_cached_skeleton(filename: str, num_frames: int) -> Optional[np.ndarray]:
    """
    Try to load pre-extracted skeleton from cache.
    Returns sampled skeleton or None if not found.
    """
    kth_info = extract_kth_video_id(filename)
    if not kth_info:
        return None

    action, cache_name = kth_info
    cache_path = Config.SKELETON_CACHE_DIR / action / f"{cache_name}.npy"

    if not cache_path.exists():
        logger.debug(f"Cache miss: {cache_path}")
        return None

    try:
        # Load full skeleton (360 frames, 18 keypoints, 2 coords)
        full_skeleton = np.load(cache_path)
        total_frames = full_skeleton.shape[0]

        # Sample frames uniformly (same logic as training)
        if total_frames >= num_frames:
            indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        else:
            indices = np.arange(num_frames) % total_frames

        sampled = full_skeleton[indices].astype(np.float32)
        logger.info(f"Cache HIT: {cache_name} -> {sampled.shape}")
        return sampled
    except Exception as e:
        logger.warning(f"Failed to load cache {cache_path}: {e}")
        return None

# =============================================================================
# Model Management
# =============================================================================

def get_checkpoint_path(model_name: str, frames: int, normalize: bool) -> Path:
    norm_suffix = "norm" if normalize else "nonorm"
    # Try frame-specific directory first, then generic checkpoints
    frame_specific = Config.CHECKPOINT_BASE / f"checkpoints_{frames}f" / f"{model_name}_{norm_suffix}" / "best_model.pth"
    if frame_specific.exists():
        return frame_specific
    return Config.CHECKPOINT_BASE / "checkpoints" / f"{model_name}_{norm_suffix}" / "best_model.pth"

def get_results_path(model_name: str, frames: int, normalize: bool) -> Path:
    norm_suffix = "norm" if normalize else "nonorm"
    # Try frame-specific directory first, then generic checkpoints
    frame_specific = Config.CHECKPOINT_BASE / f"checkpoints_{frames}f" / f"{model_name}_{norm_suffix}" / "results.json"
    if frame_specific.exists():
        return frame_specific
    return Config.CHECKPOINT_BASE / "checkpoints" / f"{model_name}_{norm_suffix}" / "results.json"

def load_model_info(model_name: str, frames: int, normalize: bool) -> Optional[Dict]:
    results_path = get_results_path(model_name, frames, normalize)
    if results_path.exists():
        with open(results_path, 'r') as f:
            return json.load(f)
    return None

def load_model(model_name: str, frames: int, normalize: bool) -> bool:
    cache_key = f"{model_name}_{frames}f_{'norm' if normalize else 'nonorm'}"

    if cache_key in state.model_cache:
        state.current_model = state.model_cache[cache_key]
        state.current_config = {'name': model_name, 'frames': frames, 'normalize': normalize}
        logger.info(f"Using cached model: {cache_key}")
        return True

    if state.device is None:
        state.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {state.device}")

    try:
        model = get_model(model_name, num_classes=6, num_keypoints=18, num_frames=frames)
    except Exception as e:
        logger.error(f"Error creating model: {e}")
        return False

    checkpoint_path = get_checkpoint_path(model_name, frames, normalize)
    if checkpoint_path.exists():
        try:
            checkpoint = torch.load(checkpoint_path, map_location=state.device, weights_only=True)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded model from {checkpoint_path}")
        except Exception as e:
            logger.error(f"Error loading checkpoint: {e}")
            return False
    else:
        logger.warning(f"Checkpoint not found: {checkpoint_path}")
        return False

    model = model.to(state.device)
    model.eval()

    state.model_cache[cache_key] = model
    state.current_model = model
    state.current_config = {'name': model_name, 'frames': frames, 'normalize': normalize}
    return True

# =============================================================================
# Normalization
# =============================================================================

def normalize_anatomical(skeleton: np.ndarray) -> np.ndarray:
    SHOULDER_RIGHT, SHOULDER_LEFT = 2, 5
    HIP_RIGHT, HIP_LEFT = 8, 11

    hip_mid = (skeleton[:, HIP_LEFT, :] + skeleton[:, HIP_RIGHT, :]) / 2
    skeleton = skeleton - hip_mid[:, np.newaxis, :]

    left_torso = np.linalg.norm(skeleton[:, SHOULDER_LEFT, :] - skeleton[:, HIP_LEFT, :], axis=1)
    right_torso = np.linalg.norm(skeleton[:, SHOULDER_RIGHT, :] - skeleton[:, HIP_RIGHT, :], axis=1)
    torso_mean = ((left_torso + right_torso) / 2).mean()

    if torso_mean > 1e-6:
        skeleton = skeleton / torso_mean

    return skeleton

# =============================================================================
# Startup/Shutdown
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting inference service...")
    state.skeleton_extractor = SkeletonExtractor()
    load_model('minimal_se', 64, True)
    logger.info("Inference service ready")
    yield
    # Shutdown
    logger.info("Shutting down inference service...")
    if state.skeleton_extractor:
        state.skeleton_extractor.close()

# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(
    title="Action Recognition Inference Service",
    description="""
## Skeleton-based Human Action Recognition API

This service provides real-time action recognition using 3D CNN models trained on skeleton data.

### Features
- **Multiple Model Architectures**: Tiny, Minimal, and Advanced variants
- **Configurable Frame Sampling**: 32 or 64 frames per video
- **Anatomical Normalization**: Optional skeleton normalization
- **Real-time Inference**: Fast predictions on uploaded videos

### Supported Actions (KTH Dataset)
- Boxing
- Hand Clapping
- Hand Waving
- Jogging
- Running
- Walking
    """,
    version="1.0.0",
    lifespan=lifespan,
    openapi_tags=[
        {"name": "Health", "description": "Service health and status"},
        {"name": "Models", "description": "Model management and information"},
        {"name": "Prediction", "description": "Video prediction endpoints"},
    ]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=Config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# Endpoints
# =============================================================================

@app.get("/health", response_model=HealthResponse, tags=["Health"],
         summary="Check service health",
         description="Returns the current health status and loaded model information.")
async def health():
    return {
        "status": "healthy",
        "model_loaded": state.current_model is not None,
        "current_config": state.current_config if state.current_model else None,
        "device": str(state.device) if state.device else "not initialized"
    }

@app.get("/model_info", response_model=ModelInfoResponse, tags=["Models"],
         summary="Get current model information",
         description="Returns detailed information about the currently loaded model including parameters, training metrics, and configuration.")
async def model_info():
    if state.current_model is None:
        raise HTTPException(status_code=400, detail="No model loaded")

    info = load_model_info(
        state.current_config['name'],
        state.current_config['frames'],
        state.current_config['normalize']
    )

    return {
        "config": state.current_config,
        "num_params": count_parameters(state.current_model),
        "results": info,
        "device": str(state.device),
        "classes": Config.KTH_CLASSES
    }

@app.get("/available_models", tags=["Models"],
         summary="List all available models",
         description="Returns a list of all trained model configurations with their performance metrics.")
async def available_models():
    models_info = []
    for model_name in MODELS.keys():
        for frames in [32, 64]:
            for normalize in [True, False]:
                info = load_model_info(model_name, frames, normalize)
                if info:
                    models_info.append({
                        "model": model_name,
                        "frames": frames,
                        "normalize": normalize,
                        "test_acc": info.get("test_acc", 0),
                        "val_acc": info.get("best_val_acc", 0),
                        "params": info.get("num_params", 0),
                        "class_acc": info.get("class_acc", {}),
                        "training_time": info.get("total_training_time_sec", 0),
                        "gpu_memory": info.get("gpu_peak_memory_mb", 0),
                    })
    return models_info

@app.post("/switch_model", response_model=ModelSwitchResponse, tags=["Models"],
          summary="Switch to a different model",
          description="Load a different model architecture with specified frame count and normalization settings.")
async def switch_model(config: ModelConfigRequest):
    if config.model not in MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model: {config.model}")

    if config.frames not in [32, 64]:
        raise HTTPException(status_code=400, detail="Frames must be 32 or 64")

    success = load_model(config.model, config.frames, config.normalize)

    if success:
        info = load_model_info(config.model, config.frames, config.normalize)
        return {"success": True, "config": state.current_config, "info": info}
    else:
        raise HTTPException(status_code=500, detail="Failed to load model")

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"],
          summary="Predict action from video",
          description="Extract skeleton from video and predict the action class using the currently loaded model.")
async def predict(request: PredictRequest):
    if state.current_model is None:
        raise HTTPException(status_code=400, detail="No model loaded")

    video_path = request.video_path
    if not Path(video_path).exists():
        raise HTTPException(status_code=404, detail="Video file not found")

    try:
        num_frames = state.current_config['frames']
        do_normalize = state.current_config['normalize']

        # Try cache first (instant for KTH videos!)
        filename = Path(video_path).name
        skeleton = load_cached_skeleton(filename, num_frames)

        if skeleton is None:
            # Fall back to live extraction
            logger.info(f"Cache miss, extracting skeleton live: {filename}")
            skeleton = state.skeleton_extractor.extract_video_skeleton(video_path, num_frames)

        if do_normalize:
            skeleton = normalize_anatomical(skeleton)

        skeleton_tensor = torch.from_numpy(skeleton).float().unsqueeze(0).to(state.device)

        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                outputs = state.current_model(skeleton_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            probabilities = probabilities.cpu().numpy()[0]

        predicted_idx = int(np.argmax(probabilities))
        predicted_class = Config.KTH_CLASSES[predicted_idx]

        return {
            "predicted_class": predicted_class,
            "predicted_probability": float(probabilities[predicted_idx]),
            "all_probabilities": {
                cls: float(prob) for cls, prob in zip(Config.KTH_CLASSES, probabilities)
            },
            "used_config": state.current_config
        }

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        log_level="info"
    )
