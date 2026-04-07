# Hunting for Exoplanets with AI

An end-to-end exoplanet candidate analysis project built around the Kepler KOI catalog, a TensorFlow classifier, and a polished React interface for interactive exploration.

## What the project does

- Loads and preprocesses Kepler candidate data with engineered astrophysical features
- Trains a batch-normalized TensorFlow model to score likely confirmed exoplanets
- Exposes a FastAPI backend for health checks, dataset summaries, analysis, and prediction
- Provides a React dashboard for running analyses and visualizing synthetic transit light curves derived from real catalog rows

## Architecture

- `src/data_processing/preprocess.py`: canonical data loading, feature engineering, scaling, and train/validation/test splitting
- `src/models/model.py`: configurable batch-normalized CNN architecture, epoch-budgeted training, and autotuning search space
- `src/main.py`: training entry point with stratified cross-validation and self-hypertuning
- `src/backend/main.py`: canonical backend API used in local development
- `frontend/`: React dashboard

## Quick start

### Backend

```bash
pip install -r requirements.txt
python -m src.run_server
```

The API starts on `http://localhost:8000`.

### Frontend

```bash
cd frontend
npm install
npm start
```

The dashboard starts on `http://localhost:3000`.

## Training a model

```bash
python -m src.main
```

This will:

- load the Kepler KOI catalog from `data/kepler_koi.csv`
- generate engineered numerical features
- save train/validation/test numpy arrays into `data/`
- run self-hypertuning over multiple candidate CNN configurations
- evaluate candidates with stratified cross-validation
- train the final batch-normalized CNN with a 150-epoch budget and a 100-epoch minimum before early stopping can trigger
- save a training-history HTML report into `models/`
- save an autotuning summary JSON into `models/`

## API overview

- `GET /`: service metadata
- `GET /health`: service status and loaded assets
- `GET /datasets`: available dataset summaries
- `POST /analyze`: returns an analyzed candidate plus light-curve visualization data
- `POST /predict`: scores a feature vector using the trained model

## Notes

- Kepler is the primary supported training dataset.
- If the optional TESS export is missing, the API stays fully functional in Kepler-only mode.
- The backend falls back to heuristic scoring when a trained model file is not available, which keeps the demo usable during setup.
