'use client';

import { memo, useCallback } from 'react';
import type { ModelConfig } from '@/types';
import { MODEL_NAMES } from '@/types';

interface ModelSelectorProps {
  config: ModelConfig;
  onChange: (config: ModelConfig) => void;
  isLoading: boolean;
}

export const ModelSelector = memo(function ModelSelector({ config, onChange, isLoading }: ModelSelectorProps) {
  const handleModelChange = useCallback((e: React.ChangeEvent<HTMLSelectElement>) => {
    onChange({ ...config, model: e.target.value });
  }, [config, onChange]);

  const handleFrames32 = useCallback(() => {
    if (config.frames !== 32) onChange({ ...config, frames: 32 });
  }, [config, onChange]);

  const handleFrames64 = useCallback(() => {
    if (config.frames !== 64) onChange({ ...config, frames: 64 });
  }, [config, onChange]);

  const handleNormalizeTrue = useCallback(() => {
    if (!config.normalize) onChange({ ...config, normalize: true });
  }, [config, onChange]);

  const handleNormalizeFalse = useCallback(() => {
    if (config.normalize) onChange({ ...config, normalize: false });
  }, [config, onChange]);

  return (
    <div className="model-selection">
      {isLoading && <div className="loading-overlay"><div className="spinner" /></div>}

      <div className="select-group">
        <label className="select-label">Architecture</label>
        <div className="custom-select">
          <select
            value={config.model}
            onChange={handleModelChange}
            disabled={isLoading}
          >
            <optgroup label="Tiny (~5-10K params)">
              <option value="tiny_base">Tiny Base</option>
              <option value="tiny_se">Tiny SE</option>
            </optgroup>
            <optgroup label="Minimal (~66K params)">
              <option value="minimal_base">Minimal Base</option>
              <option value="minimal_residual">Minimal Residual</option>
              <option value="minimal_se">Minimal SE</option>
            </optgroup>
            <optgroup label="Advanced (~200K params)">
              <option value="advanced_base">Advanced Base</option>
              <option value="advanced_residual">Advanced Residual</option>
              <option value="advanced_se">Advanced SE</option>
            </optgroup>
          </select>
        </div>
      </div>

      <div className="select-group">
        <label className="select-label">Frame Count</label>
        <div className="toggle-group">
          <button
            className={`toggle-btn ${config.frames === 32 ? 'active' : ''}`}
            onClick={handleFrames32}
            disabled={isLoading}
          >
            32 frames
          </button>
          <button
            className={`toggle-btn ${config.frames === 64 ? 'active' : ''}`}
            onClick={handleFrames64}
            disabled={isLoading}
          >
            64 frames
          </button>
        </div>
      </div>

      <div className="select-group">
        <label className="select-label">Normalization</label>
        <div className="toggle-group">
          <button
            className={`toggle-btn ${config.normalize ? 'active' : ''}`}
            onClick={handleNormalizeTrue}
            disabled={isLoading}
          >
            Yes
          </button>
          <button
            className={`toggle-btn ${!config.normalize ? 'active' : ''}`}
            onClick={handleNormalizeFalse}
            disabled={isLoading}
          >
            No
          </button>
        </div>
      </div>

    </div>
  );
});
