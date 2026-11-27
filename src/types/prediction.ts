export interface ModelMetadata {
  architecture: string;
  dataset: string;
  trainSamples: number;
  testSamples: number;
  epochs: number;
  testAccuracy: number;
  testLoss: number;
  totalParams: number;
  trainedAt: string;
}

export interface DigitPrediction {
  index: number;
  digit: number;
  confidence: number;
  probabilities: number[];
  processed_preview: number[];
  bbox: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
}

export interface PredictionResponse {
  detected: boolean;
  message?: string;
  error?: string;
  predicted_digit?: number;
  recognized_number?: string;
  confidence?: number;
  probabilities: number[];
  processed_preview?: number[];
  digits?: DigitPrediction[];
  image_dimensions?: {
    width: number;
    height: number;
  };
  inference_ms?: number;
}

export interface HistoryEntry {
  id: string;
  label: string;
  digit: number;
  confidence: number;
  probabilities: number[];
  previewPixels: number[];
  digits?: DigitPrediction[];
  imageDimensions?: {
    width: number;
    height: number;
  };
  thumbnailUrl: string;
  timestamp: string;
  inferenceMs: number;
  source: 'canvas' | 'upload';
}
