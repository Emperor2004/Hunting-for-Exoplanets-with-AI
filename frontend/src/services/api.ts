import axios, { AxiosError } from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_BASE_URL || 'http://localhost:8000';

const axiosInstance = axios.create({
  baseURL: API_BASE_URL,
  timeout: 10000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export interface AnalysisParams {
  dataSource: 'kepler' | 'tess';
  transitDuration?: number;
  periodRange?: number;
}

export interface DatasetSummary {
  source: string;
  rows: number;
  columns: number;
  updated_at: string;
  class_breakdown?: Record<string, number>;
}

export interface Dataset {
  id: 'kepler' | 'tess';
  name: string;
  description: string;
  summary?: DatasetSummary;
}

export interface AnalysisMetadata {
  [key: string]: string | number | null;
}

export interface AnalysisStats {
  mean_flux: number;
  flux_std: number;
  points: number;
}

export interface LightCurveData {
  time: number[];
  flux: number[];
  predicted_class: string;
  confidence: number;
  source: string;
  metadata?: AnalysisMetadata;
  stats?: AnalysisStats;
}

export interface AnalysisResult {
  success: boolean;
  message: string;
  data?: LightCurveData;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  datasets: Record<string, boolean>;
  timestamp: string;
}

export interface APIError {
  message: string;
  code?: string;
  status?: number;
}

const handleAPIError = (error: unknown): never => {
  const apiError: APIError = {
    message: 'An unknown error occurred',
  };

  if (error instanceof AxiosError) {
    apiError.message = error.response?.data?.detail || error.message;
    apiError.status = error.response?.status;
    apiError.code = error.code;
  }

  throw apiError;
};

const api = {
  async analyzeData(params: AnalysisParams): Promise<AnalysisResult> {
    try {
      const response = await axiosInstance.post<AnalysisResult>('/analyze', params);
      return response.data;
    } catch (error) {
      return handleAPIError(error);
    }
  },

  async getDatasets(): Promise<Dataset[]> {
    try {
      const response = await axiosInstance.get<{ datasets: Dataset[] }>('/datasets');
      return response.data.datasets;
    } catch (error) {
      return handleAPIError(error);
    }
  },

  async healthCheck(): Promise<HealthResponse> {
    try {
      const response = await axiosInstance.get<HealthResponse>('/health');
      return response.data;
    } catch (error) {
      return handleAPIError(error);
    }
  },
};

export default api;
