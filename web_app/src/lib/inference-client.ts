/**
 * Client for communicating with the Python inference microservice
 */

const INFERENCE_SERVICE_URL = process.env.INFERENCE_SERVICE_URL || 'http://localhost:8000';
const INFERENCE_TIMEOUT = 60000; // 60 seconds

interface InferenceError {
  error: string;
  detail?: string;
}

interface ModelInfo {
  model: string;
  frames: number;
  normalize: boolean;
  test_acc: number;
  val_acc: number;
  params: number;
  class_acc: Record<string, number>;
  training_time: number;
  gpu_memory: number;
}

interface PredictionResult {
  predicted_class: string;
  predicted_probability: number;
  all_probabilities: Record<string, number>;
  model_config: {
    name: string;
    frames: number;
    normalize: boolean;
  };
}

interface HealthStatus {
  status: string;
  model_loaded: boolean;
  current_config: {
    name: string;
    frames: number;
    normalize: boolean;
  } | null;
  device: string;
}

async function fetchWithTimeout(
  url: string,
  options: RequestInit = {},
  timeout: number = INFERENCE_TIMEOUT
): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeout);

  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    clearTimeout(timeoutId);
    return response;
  } catch (error) {
    clearTimeout(timeoutId);
    if (error instanceof Error && error.name === 'AbortError') {
      throw new Error('Inference service request timed out');
    }
    throw error;
  }
}

export const inferenceClient = {
  /**
   * Check if inference service is healthy
   */
  async health(): Promise<HealthStatus> {
    try {
      const response = await fetchWithTimeout(`${INFERENCE_SERVICE_URL}/health`, {
        method: 'GET',
      }, 5000);

      if (!response.ok) {
        throw new Error(`Health check failed: ${response.status}`);
      }

      return await response.json();
    } catch (error) {
      throw new Error(`Inference service unavailable: ${error instanceof Error ? error.message : 'Unknown error'}`);
    }
  },

  /**
   * Switch model configuration
   */
  async switchModel(config: {
    model: string;
    frames: number;
    normalize: boolean;
  }): Promise<{ success: boolean; config: typeof config; info: ModelInfo | null }> {
    const response = await fetchWithTimeout(`${INFERENCE_SERVICE_URL}/switch_model`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });

    if (!response.ok) {
      const error: InferenceError = await response.json();
      throw new Error(error.error || 'Failed to switch model');
    }

    return await response.json();
  },

  /**
   * Get current model info
   */
  async getModelInfo(): Promise<{
    config: { name: string; frames: number; normalize: boolean };
    num_params: number;
    results: ModelInfo | null;
    device: string;
    classes: string[];
  }> {
    const response = await fetchWithTimeout(`${INFERENCE_SERVICE_URL}/model_info`);

    if (!response.ok) {
      const error: InferenceError = await response.json();
      throw new Error(error.error || 'Failed to get model info');
    }

    return await response.json();
  },

  /**
   * Get all available models
   */
  async getAvailableModels(): Promise<ModelInfo[]> {
    const response = await fetchWithTimeout(`${INFERENCE_SERVICE_URL}/available_models`);

    if (!response.ok) {
      throw new Error('Failed to get available models');
    }

    return await response.json();
  },

  /**
   * Run prediction on a video file
   */
  async predict(videoPath: string): Promise<PredictionResult> {
    const response = await fetchWithTimeout(
      `${INFERENCE_SERVICE_URL}/predict`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_path: videoPath }),
      },
      INFERENCE_TIMEOUT
    );

    if (!response.ok) {
      const error: InferenceError = await response.json();
      throw new Error(error.error || 'Prediction failed');
    }

    return await response.json();
  },

};
