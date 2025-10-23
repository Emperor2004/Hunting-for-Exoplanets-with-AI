"""
FastAPI application for real-time exoplanet detection and visualization.
"""
from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path
import numpy as np
import tensorflow as tf
from pydantic import BaseModel
from typing import List, Dict, Optional
import json
import logging
from datetime import datetime
import lightkurve as lk
from sse_starlette.sse import EventSourceResponse
import asyncio
import plotly.graph_objects as go
from astropy.timeseries import BoxLeastSquares
from astropy.coordinates import SkyCoord
import astropy.units as u

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Exoplanet Detection API",
    description="Real-time exoplanet detection with visualizations",
    version="1.0.0"
)

# Mount static files and templates
static_path = Path(__file__).parent.parent / "static"
templates_path = Path(__file__).parent.parent / "templates"
app.mount("/static", StaticFiles(directory=str(static_path)), name="static")
templates = Jinja2Templates(directory=str(templates_path))

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model at startup
model = None

class PredictionInput(BaseModel):
    features: List[float]

class PredictionOutput(BaseModel):
    prediction: float
    probability: float
    timestamp: str

class LightCurveOutput(BaseModel):
    target_id: str
    time: List[float]
    flux: List[float]
    transits: List[Dict[str, float]]
    bbox: Dict[str, List[float]]

@app.on_event("startup")
async def load_model():
    """Load the model at startup."""
    global model
    try:
        # Load the model directly from the saved file
        model = tf.keras.models.load_model("src/models/trained_model.h5")
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise HTTPException(status_code=500, detail="Could not load model")

@app.post("/predict", response_model=PredictionOutput)
async def predict(input_data: PredictionInput):
    """
    Make predictions on input data.
    
    Args:
        input_data: Input features for prediction
        
    Returns:
        Prediction results
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Reshape input for model
        features = np.array(input_data.features).reshape(1, -1, 1)
        
        # Make prediction
        prediction = model.predict(features)[0][0]
        
        return PredictionOutput(
            prediction=int(prediction > 0.5),
            probability=float(prediction),
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        logger.error(f"Error making prediction: {str(e)}")
        raise HTTPException(status_code=500, detail="Error making prediction")

@app.get("/fetch-lightcurve")
async def fetch_lightcurve(
    target_id: str = Query(..., description="Kepler/TESS target ID"),
    sector: Optional[int] = Query(None, description="TESS sector number"),
    quarter: Optional[int] = Query(None, description="Kepler quarter number")
):
    """
    Fetch and analyze light curve data in real-time.
    
    Args:
        target_id: Target ID (Kepler/TESS ID)
        sector: TESS sector number (optional)
        quarter: Kepler quarter number (optional)
        
    Returns:
        Light curve data with transit detections
    """
    try:
        # Search for target
        search_result = lk.search_lightcurve(target_id)
        if len(search_result) == 0:
            raise HTTPException(status_code=404, detail="Target not found")
            
        # Download light curve
        lc = search_result.download()
        if isinstance(lc, list):
            lc = lc[0]
            
        # Clean and normalize the light curve
        lc = lc.remove_outliers().normalize()
        
        # Run Box Least Squares for transit detection
        time = lc.time.value
        flux = lc.flux.value
        bls = BoxLeastSquares(time * u.day, flux)
        periods = np.linspace(1, 30, 10000) * u.day
        results = bls.power(periods, 0.1)
        
        # Find transit times
        transit_mask = results.power > np.percentile(results.power, 95)
        transit_times = time[transit_mask]
        transits = [{"time": float(t)} for t in transit_times]
        
        # Calculate bounding box for visualization
        flux_mean = np.mean(flux)
        flux_std = np.std(flux)
        bbox = {
            "x": [time[0], time[-1]],
            "y": [flux_mean - 3*flux_std, flux_mean + 3*flux_std]
        }
        
        return LightCurveOutput(
            target_id=target_id,
            time=time.tolist(),
            flux=flux.tolist(),
            transits=transits,
            bbox=bbox
        )
        
    except Exception as e:
        logger.error(f"Error processing light curve: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the main visualization interface."""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/stream-detections")
async def stream_detections(
    target_id: str = Query(..., description="Kepler/TESS target ID"),
    duration: int = Query(3600, description="Streaming duration in seconds")
):
    """
    Stream real-time exoplanet detections.
    
    Args:
        target_id: Target ID (Kepler/TESS ID)
        duration: Streaming duration in seconds
        
    Returns:
        Server-sent events with detection updates
    """
    async def event_generator():
        try:
            end_time = datetime.now().timestamp() + duration
            while datetime.now().timestamp() < end_time:
                # Fetch new data
                lc_data = await fetch_lightcurve(target_id)
                
                # Make prediction
                if model is not None:
                    features = np.array(lc_data.flux).reshape(1, -1, 1)
                    prediction = float(model.predict(features)[0][0])
                else:
                    prediction = 0.0
                
                # Send update
                yield {
                    "event": "update",
                    "data": json.dumps({
                        "target_id": target_id,
                        "timestamp": datetime.now().isoformat(),
                        "prediction": prediction,
                        "transits": lc_data.transits
                    })
                }
                
                await asyncio.sleep(10)  # Update every 10 seconds
                
        except Exception as e:
            logger.error(f"Error in streaming: {str(e)}")
            yield {
                "event": "error",
                "data": str(e)
            }

    return EventSourceResponse(event_generator())
    
    try:
        # Read and process CSV file
        content = await file.read()
        np_array = np.loadtxt(content.decode('utf-8').splitlines(), delimiter=',')
        
        # Reshape for model
        features = np_array.reshape(np_array.shape[0], -1, 1)
        
        # Make predictions
        predictions = model.predict(features)
        
        return {
            "predictions": [float(p) for p in predictions],
            "labels": [int(p > 0.5) for p in predictions],
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error processing batch prediction: {str(e)}")
        raise HTTPException(status_code=500, detail="Error processing batch prediction")

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.now().isoformat()
    }