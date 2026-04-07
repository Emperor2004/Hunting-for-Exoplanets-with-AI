import React from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
} from 'chart.js';
import { Line } from 'react-chartjs-2';
import { LightCurveData } from '../services/api';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend
);

interface LightCurveChartProps {
  data: LightCurveData;
}

const LightCurveChart: React.FC<LightCurveChartProps> = ({ data }) => {
  const chartData = {
    labels: data.time,
    datasets: [
      {
        label: `${data.source.toUpperCase()} light curve`,
        data: data.flux,
        borderColor: '#79f2c0',
        backgroundColor: 'rgba(121, 242, 192, 0.18)',
        pointRadius: 0,
        borderWidth: 2,
        tension: 0.28,
        fill: true,
      }
    ],
  };

  const options = {
    responsive: true,
    plugins: {
      legend: {
        position: 'top' as const,
        labels: {
          color: '#d9f2ff',
        },
      },
      title: {
        display: true,
        text: 'Transit Light Curve Reconstruction',
        color: '#f6fbff',
      },
    },
    scales: {
      x: {
        title: {
          display: true,
          text: 'Time (days)',
          color: '#8fb3c9',
        },
        grid: {
          color: 'rgba(143, 179, 201, 0.16)',
        },
        ticks: {
          color: '#b9d3e3',
        },
      },
      y: {
        title: {
          display: true,
          text: 'Normalized flux',
          color: '#8fb3c9',
        },
        grid: {
          color: 'rgba(143, 179, 201, 0.16)',
        },
        ticks: {
          color: '#b9d3e3',
        },
      },
    },
  };

  return (
    <div className="chart-frame">
      <Line options={options} data={chartData} />
    </div>
  );
};

export default LightCurveChart;
