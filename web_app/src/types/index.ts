/**
 * Shared TypeScript types
 */

export interface ModelConfig {
  model: string;
  frames: number;
  normalize: boolean;
}

export interface ModelInfo {
  model: string;
  normalize: boolean;
  test_acc: number;
  best_val_acc: number;
  num_params: number;
  class_acc: Record<string, number>;
  total_training_time_sec: number;
  gpu_peak_memory_mb: number;
}

export interface PredictionResult {
  predicted_class: string;
  predicted_probability: number;
  all_probabilities: Record<string, number>;
  used_config: ModelConfig;
}

export interface VideoInfo {
  filename: string;
  width: number;
  height: number;
  duration: number;
  fps: number;
  frame_count: number;
}

export interface UploadResponse {
  success: boolean;
  filename: string;
  video_url: string;
  video_info: VideoInfo;
  localUrl?: string; // Object URL for local preview
}

export interface ApiError {
  error: string;
  message?: string;
  retryAfter?: number;
}

export const KTH_CLASSES = [
  'boxing',
  'handclapping',
  'handwaving',
  'jogging',
  'running',
  'walking',
] as const;

export type KTHClass = typeof KTH_CLASSES[number];

export const MODEL_NAMES = [
  'tiny_base',
  'tiny_se',
  'minimal_base',
  'minimal_residual',
  'minimal_se',
  'advanced_base',
  'advanced_residual',
  'advanced_se',
] as const;

export type ModelName = typeof MODEL_NAMES[number];

export const MODEL_CATEGORIES = {
  tiny: ['tiny_base', 'tiny_se'] as ModelName[],
  minimal: ['minimal_base', 'minimal_residual', 'minimal_se'] as ModelName[],
  advanced: ['advanced_base', 'advanced_residual', 'advanced_se'] as ModelName[],
};
