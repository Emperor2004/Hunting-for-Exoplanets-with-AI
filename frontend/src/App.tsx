import React, { startTransition, useState } from 'react';
import DataAnalysis from './components/DataAnalysis';
import DataVisualization from './components/DataVisualization';
import { AnalysisResult } from './services/api';

function App() {
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null);

  const handleAnalysisComplete = (result: AnalysisResult) => {
    startTransition(() => {
      setAnalysisResult(result);
    });
  };

  return (
    <div className="app-shell">
      <div className="app-backdrop" />
      <header className="hero">
        <div className="hero-copy">
          <p className="eyebrow">Kepler candidate intelligence</p>
          <h1>Hunting for exoplanets with a cleaner, sharper workflow.</h1>
          <p className="hero-text">
            Explore curated candidate data, generate transit visualizations, and score likely exoplanet
            detections from one focused surface.
          </p>
        </div>
        <div className="hero-metrics" aria-label="Project highlights">
          <div>
            <span>Mode</span>
            <strong>Interactive analysis</strong>
          </div>
          <div>
            <span>Primary dataset</span>
            <strong>Kepler KOI catalog</strong>
          </div>
          <div>
            <span>Backend</span>
            <strong>FastAPI + TensorFlow</strong>
          </div>
        </div>
      </header>

      <main className="workspace">
        <DataAnalysis onAnalysisComplete={handleAnalysisComplete} />
        <DataVisualization result={analysisResult} />
      </main>
    </div>
  );
}

export default App;
