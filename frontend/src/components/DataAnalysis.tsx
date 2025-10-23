import React, { useState, useEffect } from 'react';
import api, { AnalysisParams, AnalysisResult, Dataset, APIError } from '../services/api';

interface DataAnalysisProps {
  onAnalysisComplete?: (result: AnalysisResult) => void;
}

const DataAnalysis: React.FC<DataAnalysisProps> = ({ onAnalysisComplete }) => {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [params, setParams] = useState<AnalysisParams>({
    dataSource: 'kepler',
    transitDuration: undefined,
    periodRange: undefined,
  });

  useEffect(() => {
    const fetchDatasets = async () => {
      try {
        const availableDatasets = await api.getDatasets();
        setDatasets(availableDatasets);
        if (availableDatasets.length > 0) {
          setParams(prev => ({ ...prev, dataSource: availableDatasets[0].id as 'kepler' | 'tess' }));
        }
      } catch (err) {
        const apiError = err as APIError;
        setError(apiError.message);
      }
    };

    fetchDatasets();
  }, []);

  const handleAnalyze = async () => {
    try {
      setLoading(true);
      setError(null);
      const result = await api.analyzeData(params);
      if (onAnalysisComplete) {
        onAnalysisComplete(result);
      }
    } catch (err) {
      const apiError = err as APIError;
      setError(apiError.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-gray-800 rounded-lg p-6">
      <h2 className="text-xl font-semibold mb-4">Data Analysis Panel</h2>
      <div className="space-y-4">
        <div>
          <label className="block text-sm font-medium text-gray-300 mb-2">
            Select Data Source
          </label>
          <select
            value={params.dataSource}
            onChange={(e) => setParams({ ...params, dataSource: e.target.value as 'kepler' | 'tess' })}
            disabled={loading}
            className="w-full bg-gray-700 border border-gray-600 rounded-md px-3 py-2 text-white focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50"
          >
            {datasets.map(dataset => (
              <option key={dataset.id} value={dataset.id}>
                {dataset.name}
              </option>
            ))}
          </select>
          {datasets.length > 0 && (
            <p className="mt-1 text-sm text-gray-400">
              {datasets.find(d => d.id === params.dataSource)?.description}
            </p>
          )}
        </div>
        <div>
          <label className="block text-sm font-medium text-gray-300 mb-2">
            Analysis Parameters
          </label>
          <div className="grid grid-cols-2 gap-4">
            <input
              type="number"
              placeholder="Transit Duration"
              value={params.transitDuration || ''}
              onChange={(e) => setParams({ ...params, transitDuration: Number(e.target.value) })}
              disabled={loading}
              className="bg-gray-700 border border-gray-600 rounded-md px-3 py-2 text-white focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50"
            />
            <input
              type="number"
              placeholder="Period Range"
              value={params.periodRange || ''}
              onChange={(e) => setParams({ ...params, periodRange: Number(e.target.value) })}
              disabled={loading}
              className="bg-gray-700 border border-gray-600 rounded-md px-3 py-2 text-white focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:opacity-50"
            />
          </div>
        </div>
        {error && (
          <div className="bg-red-900 bg-opacity-50 border border-red-700 rounded-md p-3">
            <p className="text-red-200 text-sm">{error}</p>
          </div>
        )}
        <button
          onClick={handleAnalyze}
          disabled={loading}
          className={`w-full ${
            loading ? 'bg-blue-400 cursor-not-allowed' : 'bg-blue-600 hover:bg-blue-700'
          } text-white font-medium py-2 px-4 rounded-md transition-colors flex items-center justify-center space-x-2`}
        >
          {loading && (
            <svg className="animate-spin h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"></path>
            </svg>
          )}
          <span>{loading ? 'Analyzing...' : 'Run Analysis'}</span>
        </button>
      </div>
    </div>
  );
};

export default DataAnalysis;