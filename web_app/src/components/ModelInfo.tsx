'use client';

import { memo } from 'react';
import type { ModelInfo as ModelInfoType } from '@/types';

interface ModelInfoProps {
  info: ModelInfoType | null;
  isLoading: boolean;
}

export const ModelInfo = memo(function ModelInfo({ info, isLoading }: ModelInfoProps) {
  if (isLoading) {
    return (
      <div className="model-info-container">
        <div className="loading-skeleton" />
      </div>
    );
  }

  if (!info) {
    return null;
  }

  return (
    <div className="model-info-container">
      <table className="model-info-table">
        <tbody>
          <tr>
            <th>Test Accuracy</th>
            <td>
              <span className="accuracy-badge">
                {info.test_acc?.toFixed(1) ?? '--'}%
              </span>
            </td>
          </tr>
          <tr>
            <th>Parameters</th>
            <td>{info.num_params?.toLocaleString() ?? '--'}</td>
          </tr>
          <tr>
            <th>Training Time</th>
            <td>{info.total_training_time_sec?.toFixed(1) ?? '--'}s</td>
          </tr>
          <tr>
            <th>GPU Memory</th>
            <td>{info.gpu_peak_memory_mb?.toFixed(0) ?? '--'} MB</td>
          </tr>
        </tbody>
      </table>

      {info.class_acc && (
        <div className="class-acc-grid">
          {Object.entries(info.class_acc).map(([cls, acc]) => (
            <div key={cls} className="class-acc-item">
              <span className="class-acc-name">{cls}</span>
              <span className="class-acc-value">{acc.toFixed(1)}%</span>
            </div>
          ))}
        </div>
      )}

    </div>
  );
});
