import React, { useMemo, useRef } from 'react';
import LightCurveChart from './LightCurveChart';
import { AnalysisResult } from '../services/api';

interface DataVisualizationProps {
  result: AnalysisResult | null;
}

const DataVisualization: React.FC<DataVisualizationProps> = ({ result }) => {
  const chartRef = useRef<HTMLDivElement>(null);
  const data = result?.data;

  const metadataEntries = useMemo(
    () => Object.entries(data?.metadata || {}).filter(([, value]) => value !== null && value !== ''),
    [data]
  );

  const handleDownload = () => {
    if (!result) {
      return;
    }

    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'exoplanet-analysis.json';
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    URL.revokeObjectURL(url);
  };

  const handleExport = () => {
    const canvas = chartRef.current?.querySelector('canvas');
    if (!canvas) {
      return;
    }

    const anchor = document.createElement('a');
    anchor.href = canvas.toDataURL('image/png');
    anchor.download = 'light-curve.png';
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
  };

  return (
    <section className="visualization-panel">
      <div className="section-heading">
        <p className="eyebrow">Observatory view</p>
        <h2>Read the candidate signal at a glance.</h2>
        <p>
          Every run returns a visualization-first summary with confidence, mission context, and exportable
          analysis artifacts.
        </p>
      </div>

      <div ref={chartRef} className="chart-stage">
        {data ? <LightCurveChart data={data} /> : <p className="empty-state">Run an analysis to see the light curve.</p>}
      </div>

      <div className="result-overview">
        <div>
          <span>Classification</span>
          <strong>{data?.predicted_class || 'Awaiting analysis'}</strong>
        </div>
        <div>
          <span>Confidence</span>
          <strong>{data ? `${(data.confidence * 100).toFixed(1)}%` : 'N/A'}</strong>
        </div>
        <div>
          <span>Data points</span>
          <strong>{data?.stats?.points ?? 'N/A'}</strong>
        </div>
      </div>

      <div className="metadata-grid">
        {metadataEntries.length > 0 ? (
          metadataEntries.map(([key, value]) => (
            <div key={key} className="meta-row">
              <span>{key.replace(/_/g, ' ')}</span>
              <strong>{String(value)}</strong>
            </div>
          ))
        ) : (
          <div className="meta-row">
            <span>Mission context</span>
            <strong>Will appear after analysis</strong>
          </div>
        )}
      </div>

      {result?.message && <p className="result-message">{result.message}</p>}

      <div className="action-row">
        <button onClick={handleDownload} disabled={!result} className="secondary-button">
          Download JSON
        </button>
        <button onClick={handleExport} disabled={!data} className="secondary-button">
          Export Plot
        </button>
      </div>
    </section>
  );
};

export default DataVisualization;
