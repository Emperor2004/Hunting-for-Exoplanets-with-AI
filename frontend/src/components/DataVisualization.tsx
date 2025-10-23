import React, { useRef } from 'react';
import LightCurveChart from './LightCurveChart';

interface DataVisualizationProps {
  data?: any; // Update this type based on your actual data structure
}

const DataVisualization: React.FC<DataVisualizationProps> = ({ data }) => {
  const chartRef = useRef<HTMLDivElement>(null);

  const handleDownload = () => {
    if (data) {
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'analysis-results.json';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }
  };

  const handleExport = () => {
    if (chartRef.current) {
      // Convert chart to image and download
      const canvas = chartRef.current.querySelector('canvas');
      if (canvas) {
        const url = canvas.toDataURL('image/png');
        const a = document.createElement('a');
        a.href = url;
        a.download = 'light-curve.png';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
      }
    }
  };

  return (
    <div className="bg-gray-800 rounded-lg p-6">
      <h2 className="text-xl font-semibold mb-4">Data Visualization Panel</h2>
      <div className="space-y-4">
        <div ref={chartRef} className="bg-gray-700 rounded-lg p-4 h-64 flex items-center justify-center">
          {data ? (
            <LightCurveChart data={data} />
          ) : (
            <p className="text-gray-400">Run analysis to see visualization</p>
          )}
        </div>
        <div className="grid grid-cols-2 gap-4">
          <button
            onClick={handleDownload}
            disabled={!data}
            className={`${
              data ? 'bg-blue-600 hover:bg-blue-700' : 'bg-blue-400 cursor-not-allowed'
            } text-white font-medium py-2 px-4 rounded-md transition-colors`}
          >
            Download Data
          </button>
          <button
            onClick={handleExport}
            disabled={!data}
            className={`${
              data ? 'bg-green-600 hover:bg-green-700' : 'bg-green-400 cursor-not-allowed'
            } text-white font-medium py-2 px-4 rounded-md transition-colors`}
          >
            Export Plot
          </button>
        </div>
      </div>
    </div>
  );
};

export default DataVisualization;