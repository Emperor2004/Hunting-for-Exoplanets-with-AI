import React, { useEffect, useState } from 'react';
import api, { APIError, AnalysisParams, AnalysisResult, Dataset, HealthResponse } from '../services/api';

interface DataAnalysisProps {
  onAnalysisComplete?: (result: AnalysisResult) => void;
}

const DataAnalysis: React.FC<DataAnalysisProps> = ({ onAnalysisComplete }) => {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [params, setParams] = useState<AnalysisParams>({
    dataSource: 'kepler',
    transitDuration: undefined,
    periodRange: undefined,
  });

  useEffect(() => {
    const fetchDatasets = async () => {
      try {
        const [availableDatasets, healthResponse] = await Promise.all([
          api.getDatasets(),
          api.healthCheck(),
        ]);
        setDatasets(availableDatasets);
        setHealth(healthResponse);
        if (availableDatasets.length > 0) {
          setParams((prev) => ({ ...prev, dataSource: availableDatasets[0].id }));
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
    <section className="analysis-panel">
      <div className="section-heading">
        <p className="eyebrow">Control room</p>
        <h2>Run a focused candidate analysis.</h2>
        <p>
          Choose a catalog, tune a narrow search window, and generate a transit profile that stays tied
          to real mission metadata.
        </p>
      </div>

      <div className="status-strip">
        <div>
          <span>API status</span>
          <strong>{health?.status ?? 'Checking...'}</strong>
        </div>
        <div>
          <span>Model</span>
          <strong>{health?.model_loaded ? 'Loaded' : 'Heuristic mode'}</strong>
        </div>
        <div>
          <span>Catalogs</span>
          <strong>{datasets.length}</strong>
        </div>
      </div>

      <div className="control-grid">
        <label className="field">
          <span>Select dataset</span>
          <select
            value={params.dataSource}
            onChange={(e) => setParams({ ...params, dataSource: e.target.value as 'kepler' | 'tess' })}
            disabled={loading}
            className="field-input"
          >
            {datasets.map((dataset) => (
              <option key={dataset.id} value={dataset.id}>
                {dataset.name}
              </option>
            ))}
          </select>
          {datasets.length > 0 && (
            <small>{datasets.find((d) => d.id === params.dataSource)?.description}</small>
          )}
        </label>

        <label className="field">
          <span>Transit duration (hours)</span>
          <input
            type="number"
            min="0"
            step="0.1"
            placeholder="e.g. 6.5"
            value={params.transitDuration || ''}
            onChange={(e) =>
              setParams({
                ...params,
                transitDuration: e.target.value ? Number(e.target.value) : undefined,
              })
            }
            disabled={loading}
            className="field-input"
          />
          <small>Leave blank to use the strongest match from the selected catalog.</small>
        </label>

        <label className="field">
          <span>Maximum orbital period (days)</span>
          <input
            type="number"
            min="0"
            step="0.1"
            placeholder="e.g. 12"
            value={params.periodRange || ''}
            onChange={(e) =>
              setParams({
                ...params,
                periodRange: e.target.value ? Number(e.target.value) : undefined,
              })
            }
            disabled={loading}
            className="field-input"
          />
          <small>Useful for surfacing shorter-period candidates with clearer repeated transits.</small>
        </label>
      </div>

      <div className="dataset-grid">
        {datasets.map((dataset) => (
          <article key={dataset.id} className={`dataset-blade ${dataset.id === params.dataSource ? 'active' : ''}`}>
            <p>{dataset.name}</p>
            <strong>{dataset.summary?.rows?.toLocaleString() ?? 'Unknown'} rows</strong>
            <span>{dataset.description}</span>
          </article>
        ))}
      </div>

      {error && (
        <div className="error-banner">
          <p>{error}</p>
        </div>
      )}

      <button onClick={handleAnalyze} disabled={loading} className="primary-button">
        <span>{loading ? 'Analyzing candidate...' : 'Generate Analysis'}</span>
      </button>
    </section>
  );
};

export default DataAnalysis;
