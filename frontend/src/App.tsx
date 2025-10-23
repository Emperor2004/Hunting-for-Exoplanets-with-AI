import React, { useState } from 'react';
import DataAnalysis from './components/DataAnalysis';
import DataVisualization from './components/DataVisualization';
import { AnalysisResult } from './services/api';

function App() {
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null);

  const handleAnalysisComplete = (result: AnalysisResult) => {
    setAnalysisResult(result);
  };

  return (
    <div className="min-h-screen bg-gray-900 text-white">
      <header className="bg-gray-800 py-4">
        <div className="container mx-auto px-4">
          <h1 className="text-2xl font-bold">Exoplanet Detection</h1>
        </div>
      </header>
      <main className="container mx-auto px-4 py-8">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <DataAnalysis onAnalysisComplete={handleAnalysisComplete} />
          <DataVisualization data={analysisResult?.data} />
        </div>
        {analysisResult?.message && (
          <div className="mt-4 p-4 bg-blue-500 bg-opacity-20 rounded-lg">
            <p className="text-blue-200">{analysisResult.message}</p>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
