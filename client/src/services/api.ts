import axios, { AxiosError } from 'axios';
import type { PredictionResponse, ApiError } from '@shared/schema';

const API_BASE_URL = 'http://localhost:8000';

export class ApiService {
  private api = axios.create({
    baseURL: API_BASE_URL,
    timeout: 120000, // 2 minutes for video processing
  });

  async predictAction(file: File, drawPose: boolean = true): Promise<PredictionResponse> {
    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('draw_pose', drawPose.toString());
      const response = await this.api.post<PredictionResponse>('/api/predict', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });

      return response.data;
    } catch (error) {
      if (axios.isAxiosError(error)) {
        const axiosError = error as AxiosError<ApiError>;
        if (axiosError.response?.data) {
          throw new Error(
            axiosError.response.data.message || 
            axiosError.response.data.error || 
            'Failed to process file'
          );
        }
        if (axiosError.code === 'ECONNABORTED') {
          throw new Error('Request timeout - file processing took too long');
        }
        if (axiosError.code === 'ERR_NETWORK') {
          throw new Error('Network error - please ensure the backend server is running at ' + API_BASE_URL);
        }
      }
      throw new Error(error instanceof Error ? error.message : 'An unexpected error occurred');
    }
  }
}

export const apiService = new ApiService();
