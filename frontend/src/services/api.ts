import axios, { AxiosError } from 'axios';

const API_BASE_URL = 'http://localhost:8000';

// Create axios instance with default config
const axiosInstance = axios.create({
  baseURL: API_BASE_URL,
  timeout: 10000,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Types
export interface AnalysisParams {
  dataSource: 'kepler' | 'tess';
  transitDuration?: number;
  periodRange?: number;
}

export interface LightCurveData {
  time: number[];
  flux: number[];
  predicted_class: string;
  confidence: number;
}

export interface AnalysisResult {
  success: boolean;
  message: string;
  data?: LightCurveData;
}

export interface Dataset {
  id: string;
  name: string;
  description: string;
}

export interface APIError {
  message: string;
  code?: string;
  status?: number;
}

// Error handling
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

// API methods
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

  async healthCheck(): Promise<{ status: string; message: string }> {
    try {
      const response = await axiosInstance.get('/');
      return response.data;
    } catch (error) {
      return handleAPIError(error);
    }
  },
};

export default api;