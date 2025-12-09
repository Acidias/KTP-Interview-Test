'use client';

import { useState, useRef, useCallback, memo } from 'react';
import type { UploadResponse } from '@/types';

interface VideoUploaderProps {
  onUpload: (file: File) => Promise<UploadResponse | null>;
  uploadedVideo: UploadResponse | null;
}

export const VideoUploader = memo(function VideoUploader({ onUpload, uploadedVideo }: VideoUploaderProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(async (file: File) => {
    if (!file.type.startsWith('video/')) {
      setError('Please select a valid video file');
      return;
    }

    setError(null);
    setIsUploading(true);

    try {
      await onUpload(file);
    } finally {
      setIsUploading(false);
    }
  }, [onUpload]);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);

    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }, [handleFile]);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback(() => {
    setIsDragging(false);
  }, []);

  const handleClick = () => {
    fileInputRef.current?.click();
  };

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  };

  return (
    <div className="video-uploader">
      {/* Upload Area */}
      <div
        className={`upload-area ${isDragging ? 'dragging' : ''} ${isUploading ? 'uploading' : ''}`}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={handleClick}
      >
        {isUploading ? (
          <>
            <div className="spinner" />
            <p className="upload-text">Uploading...</p>
          </>
        ) : (
          <>
            <div className="upload-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
            </div>
            <p className="upload-text">Drag and drop your video here</p>
            <p className="upload-hint">or click to browse</p>
          </>
        )}
      </div>
      <input
        ref={fileInputRef}
        type="file"
        accept="video/*"
        onChange={handleFileInput}
        hidden
      />

      {error && (
        <div className="error-message">{error}</div>
      )}

      {/* Video Preview */}
      {uploadedVideo && (
        <div className="video-container">
          <div className="video-wrapper single">
            <div className="video-box">
              <div className="video-label">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <polygon points="23 7 16 12 23 17 23 7" />
                  <rect x="1" y="5" width="15" height="14" rx="2" ry="2" />
                </svg>
                {uploadedVideo.video_info?.filename || 'Uploaded Video'}
              </div>
              <video
                key={uploadedVideo.video_url}
                src={uploadedVideo.video_url}
                controls
                autoPlay
                loop
                muted
                playsInline
                className="video-player"
              />
            </div>
          </div>
        </div>
      )}

    </div>
  );
});
