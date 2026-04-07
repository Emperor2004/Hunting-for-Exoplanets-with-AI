import React from 'react';
import { render, screen } from '@testing-library/react';

jest.mock('./components/DataAnalysis', () => () => <div>Mock analysis panel</div>);
jest.mock('./components/DataVisualization', () => () => <div>Mock visualization panel</div>);

import App from './App';

test('renders the app headline', () => {
  render(<App />);
  expect(screen.getByText(/hunting for exoplanets/i)).toBeInTheDocument();
});
