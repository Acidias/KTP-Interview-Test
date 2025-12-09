# Human Action Recognition System

A skeleton-based 3D CNN system for human action recognition from video, with a modern Next.js web interface.

## Project Structure

```
final/
├── web_app/                    # Next.js frontend + FastAPI backend
│   ├── src/                    # Next.js source code
│   │   ├── app/               # App router pages & API routes
│   │   ├── components/        # React components
│   │   ├── lib/              # Utilities
│   │   └── types/            # TypeScript types
│   ├── inference-service/     # FastAPI prediction service
│   │   └── main.py           # Inference API
│   ├── package.json
│   └── docker-compose.yml
│
└── skeleton-v3/               # Model architecture & weights
    ├── models/               # 3D CNN architectures
    │   ├── minimal_se.py    # Best model (96.9% accuracy)
    │   ├── minimal_base.py
    │   ├── minimal_residual.py
    │   └── advanced_*.py
    ├── checkpoints/          # Trained weights
    ├── dataset.py           # Data loading
    └── train.py             # Training script
```

## Quick Start

### 1. Install Dependencies

```bash
# Frontend
cd web_app
npm install

# Backend
cd inference-service
pip install -r requirements.txt
```

### 2. Run the Application

**Option A: Docker (Recommended)**
```bash
cd web_app
docker-compose up
```

**Option B: Manual**
```bash
# Terminal 1: Start inference service
cd web_app/inference-service
python main.py

# Terminal 2: Start Next.js frontend
cd web_app
npm run dev
```

Access the app at: http://localhost:3000

## Models

| Model | Test Accuracy | Parameters |
|-------|--------------|------------|
| minimal_se (default) | 96.9% | 67K |
| minimal_base | 94.8% | 66K |
| minimal_residual | 93.8% | 68K |

## Supported Actions (KTH Dataset)

- Boxing
- Hand Clapping
- Hand Waving
- Jogging
- Running
- Walking

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service health check |
| `/model_info` | GET | Current model information |
| `/available_models` | GET | List all available models |
| `/switch_model` | POST | Switch to different model |
| `/predict` | POST | Predict action from video |

## Architecture

**Pipeline**: Video → MediaPipe → Skeleton (64 frames, 18 keypoints) → 3D CNN → 6 classes

The system uses MediaPipe Pose for skeleton extraction and a lightweight 3D CNN with Squeeze-and-Excitation attention for classification.
