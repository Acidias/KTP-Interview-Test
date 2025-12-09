'use client';

import { useState, useEffect, useCallback, useRef } from 'react';
import { ModelSelector } from '@/components/ModelSelector';
import { VideoUploader } from '@/components/VideoUploader';
import { PredictionPanel } from '@/components/PredictionPanel';
import { ModelInfo as ModelInfoComponent } from '@/components/ModelInfo';
import { Background } from '@/components/Background';
import type { ModelConfig, ModelInfo, PredictionResult, UploadResponse } from '@/types';

export default function Home() {
  // Model state
  const [modelConfig, setModelConfig] = useState<ModelConfig>({
    model: 'advanced_residual',
    frames: 64,
    normalize: true,
  });
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [isLoadingModel, setIsLoadingModel] = useState(false);

  // Video state
  const [uploadedVideo, setUploadedVideo] = useState<UploadResponse | null>(null);

  // Prediction state
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [isPredicting, setIsPredicting] = useState(false);

  // Error state
  const [error, setError] = useState<string | null>(null);

  // Refs for stable callbacks
  const uploadedVideoRef = useRef<UploadResponse | null>(null);
  uploadedVideoRef.current = uploadedVideo;

  // Speculative prediction cache - preload classification while user decides
  const cachedPredictionRef = useRef<PredictionResult | null>(null);
  const isPrefetchingRef = useRef(false);
  const prefetchPromiseRef = useRef<Promise<PredictionResult | null> | null>(null);

  // Load initial model info
  useEffect(() => {
    const fetchModelInfo = async () => {
      try {
        const response = await fetch('/api/model');
        if (response.ok) {
          const data = await response.json();
          if (data.results) {
            setModelInfo(data.results);
          }
        }
      } catch (err) {
        console.error('Failed to fetch model info:', err);
      }
    };
    fetchModelInfo();
  }, []);

  // Speculative prediction - runs in background after upload
  const speculativePredict = useCallback(async (filename: string): Promise<PredictionResult | null> => {
    if (isPrefetchingRef.current) return null;

    isPrefetchingRef.current = true;
    cachedPredictionRef.current = null;

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename }),
      });

      const data = await response.json();

      if (response.ok && !data.error) {
        cachedPredictionRef.current = data;
        return data;
      }
      return null;
    } catch {
      return null;
    } finally {
      isPrefetchingRef.current = false;
    }
  }, []);

  const handleModelChange = useCallback(async (config: ModelConfig) => {
    setIsLoadingModel(true);
    setError(null);

    // Invalidate cached prediction when model changes
    cachedPredictionRef.current = null;
    prefetchPromiseRef.current = null;

    try {
      const response = await fetch('/api/model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });

      const data = await response.json();

      if (response.ok && data.success) {
        setModelConfig(config);
        setModelInfo(data.info);
        setPrediction(null);

        // Re-trigger speculative prediction if video is ready
        const video = uploadedVideoRef.current;
        if (video) {
          prefetchPromiseRef.current = speculativePredict(video.filename);
        }
      } else {
        setError(data.error || 'Failed to switch model');
      }
    } catch {
      setError('Network error. Please try again.');
    } finally {
      setIsLoadingModel(false);
    }
  }, [speculativePredict]);

  const handleUpload = useCallback(async (file: File): Promise<UploadResponse | null> => {
    setError(null);
    setPrediction(null);

    // Clear cached prediction for new video
    cachedPredictionRef.current = null;
    prefetchPromiseRef.current = null;

    const formData = new FormData();
    formData.append('video', file);

    try {
      const response = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (response.ok && data.success) {
        setUploadedVideo(data);
        // Start speculative prediction immediately after upload
        prefetchPromiseRef.current = speculativePredict(data.filename);
        return data;
      } else {
        setError(data.error || 'Upload failed');
        return null;
      }
    } catch {
      setError('Network error during upload');
      return null;
    }
  }, [speculativePredict]);

  const handlePredict = useCallback(async () => {
    const video = uploadedVideoRef.current;
    if (!video) return;

    setIsPredicting(true);
    setError(null);

    try {
      // Check if we have a cached result (instant response!)
      if (cachedPredictionRef.current) {
        setPrediction(cachedPredictionRef.current);
        setIsPredicting(false);
        return;
      }

      // If prefetch is in progress, wait for it
      if (prefetchPromiseRef.current) {
        const cachedResult = await prefetchPromiseRef.current;
        if (cachedResult) {
          setPrediction(cachedResult);
          setIsPredicting(false);
          return;
        }
      }

      // Fallback: fetch fresh if no cache available
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename: video.filename }),
      });

      const data = await response.json();

      if (response.ok && !data.error) {
        setPrediction(data);
      } else {
        setError(data.error || 'Prediction failed');
      }
    } catch {
      setError('Network error during prediction');
    } finally {
      setIsPredicting(false);
    }
  }, []);

  return (
    <>
      <Background />
      <div className="container">
        {/* Header */}
        <header className="header">
          <h1>
            <span>Human Action </span>
            <span className="gradient-text">Recognition</span>
          </h1>
          <p className="subtitle">
            Skeleton-based 3D CNN models for video action classification
          </p>
        </header>

        {/* Model Configuration */}
        <div className="glass-card">
          <div className="card-header">
            <div className="card-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5" />
              </svg>
            </div>
            <h2 className="card-title">Model Configuration</h2>
          </div>

          <ModelSelector
            config={modelConfig}
            onChange={handleModelChange}
            isLoading={isLoadingModel}
          />

          <ModelInfoComponent info={modelInfo} isLoading={isLoadingModel} />

          {error && (
            <div className="error-message">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="10" />
                <line x1="15" y1="9" x2="9" y2="15" />
                <line x1="9" y1="9" x2="15" y2="15" />
              </svg>
              <span>{error}</span>
            </div>
          )}
        </div>

        {/* Main Content */}
        <div className="main-grid">
          {/* Video Upload */}
          <div className="glass-card">
            <div className="card-header">
              <div className="card-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" y1="3" x2="12" y2="15" />
                </svg>
              </div>
              <h2 className="card-title">Upload Video</h2>
            </div>

            <VideoUploader
              onUpload={handleUpload}
              uploadedVideo={uploadedVideo}
            />
          </div>

          {/* Prediction */}
          <div className="glass-card">
            <div className="card-header">
              <div className="card-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M22 11.08V12a10 10 0 11-5.93-9.14" />
                  <polyline points="22 4 12 14.01 9 11.01" />
                </svg>
              </div>
              <h2 className="card-title">Classification</h2>
            </div>

            <PredictionPanel
              prediction={prediction}
              isPredicting={isPredicting}
              canPredict={!!uploadedVideo}
              onPredict={handlePredict}
            />
          </div>
        </div>

        {/* Footer */}
        <footer className="footer">
          <p>Skeleton-v3 Action Recognition | KTH Dataset</p>
        </footer>
      </div>

    </>
  );
}
