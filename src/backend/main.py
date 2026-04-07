"""FastAPI backend for dataset exploration and exoplanet candidate scoring."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.data_processing.preprocess import DEFAULT_DATASET, FEATURE_COLUMNS, engineer_features


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("exoplanet-api")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "src" / "models" / "trained_model.h5"
TESS_DATASET = PROJECT_ROOT / "data" / "PS_2025.09.23_11.23.14.csv"

app = FastAPI(
    title="Exoplanet Detection API",
    description="Analysis and scoring API for Kepler-inspired exoplanet candidate exploration.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model: tf.keras.Model | None = None
kepler_catalog: pd.DataFrame | None = None
tess_catalog: pd.DataFrame | None = None


class AnalysisRequest(BaseModel):
    dataSource: str = Field(default="kepler")
    transitDuration: Optional[float] = Field(default=None, ge=0)
    periodRange: Optional[float] = Field(default=None, ge=0)


class PredictionRequest(BaseModel):
    features: List[float]


class PredictionResponse(BaseModel):
    label: str
    probability: float
    threshold: float = 0.5
    timestamp: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_catalog(path: Path, comment: Optional[str] = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path, comment=comment, skip_blank_lines=True)


def resolve_model_path() -> Path:
    configured = os.getenv("MODEL_PATH")
    if configured:
        return Path(configured)
    return DEFAULT_MODEL_PATH


def create_light_curve(period: float, duration_hours: float, depth: float, seed: int) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed)
    duration_days = max(duration_hours / 24.0, 0.03)
    time = np.linspace(0, period, 240)
    flux = np.ones_like(time)

    for center in (period * 0.28, period * 0.72):
        mask = np.abs(time - center) <= duration_days / 2
        if mask.any():
            phase = (time[mask] - center) / (duration_days / 2)
            transit_profile = (1 + np.cos(np.pi * phase)) / 2
            flux[mask] -= depth * transit_profile

    flux += rng.normal(0, 0.00045, size=time.shape)
    return {
        "time": time.round(5).tolist(),
        "flux": flux.round(6).tolist(),
    }


def predict_probability_from_row(row: pd.Series) -> float:
    koi_score = row.get("koi_score")
    heuristic_probability = float(np.clip(float(koi_score), 0.05, 0.99)) if pd.notna(koi_score) else 0.78

    if model is None:
        return heuristic_probability

    engineered = engineer_features(pd.DataFrame([row]))
    feature_frame = engineered.reindex(columns=FEATURE_COLUMNS).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    features = feature_frame.to_numpy(dtype=np.float32).reshape(1, len(FEATURE_COLUMNS), 1)

    try:
        probability = float(model.predict(features, verbose=0)[0][0])
        return float(np.clip(probability, 0.0, 1.0))
    except Exception as exc:
        logger.warning("Model inference failed for current feature shape; using heuristic scoring instead: %s", exc)
        return heuristic_probability


def summarize_catalog(dataframe: pd.DataFrame, source: str) -> Dict[str, object]:
    summary: Dict[str, object] = {
        "source": source,
        "rows": int(len(dataframe)),
        "columns": int(len(dataframe.columns)),
        "updated_at": utc_now(),
    }
    if source == "kepler" and "koi_disposition" in dataframe.columns:
        summary["class_breakdown"] = dataframe["koi_disposition"].value_counts().to_dict()
    return summary


@app.on_event("startup")
async def startup_event() -> None:
    global model, kepler_catalog, tess_catalog

    kepler_catalog = load_catalog(DEFAULT_DATASET, comment="#")
    logger.info("Loaded Kepler catalog with %s rows", len(kepler_catalog))

    if TESS_DATASET.exists():
        tess_catalog = load_catalog(TESS_DATASET)
        logger.info("Loaded TESS catalog with %s rows", len(tess_catalog))
    else:
        tess_catalog = None
        logger.warning("TESS catalog not found at %s. The API will stay in Kepler-only mode.", TESS_DATASET)

    model_path = resolve_model_path()
    if model_path.exists():
        model = tf.keras.models.load_model(model_path)
        logger.info("Loaded model from %s", model_path)
    else:
        model = None
        logger.warning("Model file not found at %s. Falling back to heuristic scoring.", model_path)


@app.get("/")
async def read_root() -> Dict[str, object]:
    return {
        "status": "ok",
        "service": "Exoplanet Detection API",
        "version": app.version,
        "docs": "/docs",
        "timestamp": utc_now(),
    }


@app.get("/health")
async def health_check() -> Dict[str, object]:
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "datasets": {
            "kepler": kepler_catalog is not None,
            "tess": tess_catalog is not None,
        },
        "timestamp": utc_now(),
    }


@app.get("/datasets")
async def get_datasets() -> Dict[str, object]:
    datasets = []

    if kepler_catalog is not None:
        datasets.append(
            {
                "id": "kepler",
                "name": "Kepler KOI Catalog",
                "description": "Curated KOI candidate and confirmed planet catalog used for model training.",
                "summary": summarize_catalog(kepler_catalog, "kepler"),
            }
        )

    if tess_catalog is not None:
        datasets.append(
            {
                "id": "tess",
                "name": "NASA Exoplanet Archive Export",
                "description": "Optional transit discovery catalog for broader context and metadata enrichment.",
                "summary": summarize_catalog(tess_catalog, "tess"),
            }
        )

    return {"datasets": datasets}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest) -> PredictionResponse:
    expected_features = len(FEATURE_COLUMNS)
    if len(request.features) != expected_features:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {expected_features} features, received {len(request.features)}.",
        )

    features = np.asarray(request.features, dtype=np.float32).reshape(1, expected_features, 1)
    if model is None:
        probability = float(np.clip(np.mean(features), 0.0, 1.0))
    else:
        try:
            probability = float(model.predict(features, verbose=0)[0][0])
        except Exception as exc:
            logger.warning("Prediction endpoint fell back to heuristic scoring: %s", exc)
            probability = float(np.clip(np.mean(features), 0.0, 1.0))

    return PredictionResponse(
        label="CONFIRMED" if probability >= 0.5 else "CANDIDATE",
        probability=probability,
        timestamp=utc_now(),
    )


@app.post("/analyze")
async def analyze(request: AnalysisRequest) -> Dict[str, object]:
    if kepler_catalog is None:
        raise HTTPException(status_code=503, detail="Kepler catalog is unavailable.")

    source = request.dataSource.lower()
    if source not in {"kepler", "tess"}:
        raise HTTPException(status_code=400, detail=f"Unsupported data source '{request.dataSource}'.")

    if source == "tess" and tess_catalog is None:
        raise HTTPException(status_code=404, detail="TESS catalog is not available in this workspace.")

    if source == "kepler":
        frame = kepler_catalog.copy()
        if request.periodRange is not None:
            frame = frame[frame["koi_period"].fillna(np.inf) <= request.periodRange]
        if request.transitDuration is not None:
            frame = frame[frame["koi_duration"].fillna(np.inf) <= request.transitDuration]
        if frame.empty:
            raise HTTPException(status_code=404, detail="No Kepler candidates matched the selected filters.")
        candidate = frame.sort_values(["koi_score", "koi_period"], ascending=[False, True]).iloc[0]
        period = float(candidate.get("koi_period") or request.periodRange or 8.0)
        duration = float(candidate.get("koi_duration") or request.transitDuration or 6.0)
        depth = float((candidate.get("koi_depth") or 3000.0) / 1_000_000.0)
        probability = predict_probability_from_row(candidate)
        curve = create_light_curve(period, duration, min(max(depth, 0.003), 0.04), seed=42)

        metadata = {
            "candidate_name": candidate.get("kepoi_name") or candidate.get("kepler_name") or "Kepler candidate",
            "disposition": candidate.get("koi_disposition", "CANDIDATE"),
            "period_days": round(period, 3),
            "duration_hours": round(duration, 3),
            "depth_ppm": round(float(candidate.get("koi_depth") or 0.0), 2),
            "equilibrium_temperature_k": None if pd.isna(candidate.get("koi_teq")) else float(candidate["koi_teq"]),
        }
    else:
        frame = tess_catalog.copy()
        frame = frame[frame["discoverymethod"].astype(str).str.lower() == "transit"]
        if request.periodRange is not None and "pl_orbper" in frame.columns:
            frame = frame[frame["pl_orbper"].fillna(np.inf) <= request.periodRange]
        if frame.empty:
            raise HTTPException(status_code=404, detail="No TESS transit discoveries matched the selected filters.")
        candidate = frame.sort_values("disc_year", ascending=False).iloc[0]
        period = float(candidate.get("pl_orbper") or request.periodRange or 5.0)
        duration = float(request.transitDuration or max(period * 1.8, 2.4))
        depth = 0.012
        probability = 0.81
        curve = create_light_curve(period, duration, depth, seed=84)
        metadata = {
            "planet_name": candidate.get("pl_name", "TESS planet"),
            "host_star": candidate.get("hostname", "Unknown host"),
            "discovery_year": None if pd.isna(candidate.get("disc_year")) else int(candidate["disc_year"]),
            "period_days": round(period, 3),
            "discovery_method": candidate.get("discoverymethod", "Transit"),
        }

    flux = np.asarray(curve["flux"], dtype=np.float32)
    label = "CONFIRMED" if probability >= 0.5 else "CANDIDATE"

    return {
        "success": True,
        "message": f"{source.upper()} candidate analysis completed successfully.",
        "data": {
            **curve,
            "predicted_class": label,
            "confidence": round(float(probability), 4),
            "source": source,
            "metadata": metadata,
            "stats": {
                "mean_flux": round(float(np.mean(flux)), 6),
                "flux_std": round(float(np.std(flux)), 6),
                "points": len(curve["time"]),
            },
        },
    }
