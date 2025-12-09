'use client';

import { memo } from 'react';
import type { PredictionResult } from '@/types';

interface PredictionPanelProps {
  prediction: PredictionResult | null;
  isPredicting: boolean;
  canPredict: boolean;
  onPredict: () => void;
}

export const PredictionPanel = memo(function PredictionPanel({
  prediction,
  isPredicting,
  canPredict,
  onPredict,
}: PredictionPanelProps) {
  return (
    <div className="prediction-panel">
      <p className="description">
        Upload a video to classify human actions using the selected model.
      </p>
      <p className="actions-list">
        Actions: Boxing, Handclapping, Handwaving, Jogging, Running, Walking
      </p>

      <button
        className="predict-btn"
        onClick={onPredict}
        disabled={!canPredict || isPredicting}
      >
        {isPredicting ? (
          <>
            <div className="spinner" />
            Classifying...
          </>
        ) : (
          <>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="12" cy="12" r="10" />
              <polygon points="10 8 16 12 10 16 10 8" />
            </svg>
            Classify Action
          </>
        )}
      </button>

      {prediction && (
        <div className="results-container">
          <div className="results-header">
            <div className="results-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
              </svg>
            </div>
            <h3>Results</h3>
          </div>

          <div className="prediction-result">
            <div className="predicted-class">{prediction.predicted_class}</div>
            <div className="predicted-confidence">
              Confidence: <span className="confidence-value">
                {(prediction.predicted_probability * 100).toFixed(1)}%
              </span>
            </div>
          </div>

          <div className="prob-section">
            <h4 className="prob-title">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <line x1="18" y1="20" x2="18" y2="10" />
                <line x1="12" y1="20" x2="12" y2="4" />
                <line x1="6" y1="20" x2="6" y2="14" />
              </svg>
              Probability Distribution
            </h4>
            <div className="probability-bars">
              {Object.entries(prediction.all_probabilities)
                .sort(([, a], [, b]) => b - a)
                .map(([className, prob], index) => (
                  <div
                    key={className}
                    className="prob-item"
                    style={{ animationDelay: `${index * 0.1}s` }}
                  >
                    <div className="prob-header">
                      <span className="prob-name">{className}</span>
                      <span className="prob-value">{(prob * 100).toFixed(1)}%</span>
                    </div>
                    <div className="prob-bar-bg">
                      <div
                        className="prob-bar"
                        style={{ width: `${prob * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
            </div>
          </div>
        </div>
      )}

    </div>
  );
});
