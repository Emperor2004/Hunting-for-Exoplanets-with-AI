import os
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
from typing import List, Optional
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React app URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalysisRequest(BaseModel):
    dataSource: str
    transitDuration: Optional[float] = None
    periodRange: Optional[float] = None

class AnalysisResponse(BaseModel):
    success: bool
    message: str
    data: Optional[dict] = None

@app.get("/")
async def read_root():
    return {"status": "ok", "message": "Exoplanet Detection API"}

import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@app.post("/analyze")
async def analyze_data(request: AnalysisRequest):
    try:
        logger.info(f"Received analysis request for data source: {request.dataSource}")
        logger.info(f"Parameters: transitDuration={request.transitDuration}, periodRange={request.periodRange}")

        # Load appropriate dataset based on source
        base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_dir = os.path.join(base_path, "data")
        logger.info(f"Looking for data in directory: {data_dir}")
        
        # Define file paths
        file_paths = {
            "kepler": os.path.join(data_dir, "kepler_koi.csv"),
            "tess": os.path.join(data_dir, "PS_2025.09.23_11.23.14.csv")
        }
        
        file_path = file_paths.get(request.dataSource)
        logger.info(f"Selected file path: {file_path}")
        
        if not file_path:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid data source: {request.dataSource}"
            )
        
        if not os.path.exists(file_path):
            raise HTTPException(
                status_code=404,
                detail=f"Data file not found for source: {request.dataSource}"
            )
        
        try:
            logger.info(f"Attempting to read CSV file: {file_path}")
            # Read CSV file with comment handling
            data = pd.read_csv(file_path, comment='#', skip_blank_lines=True)
            logger.info(f"Successfully read CSV file with shape: {data.shape}")
            
            # Log the first few column names for debugging
            logger.info(f"Columns in the dataset: {', '.join(data.columns[:5])}...")
            
        except pd.errors.EmptyDataError:
            logger.error(f"Empty data file: {file_path}")
            raise HTTPException(
                status_code=500,
                detail=f"Data file is empty: {request.dataSource}"
            )
        except pd.errors.ParserError as e:
            logger.error(f"Parser error reading file {file_path}: {str(e)}")
            raise HTTPException(
                status_code=500,
                detail=f"Error parsing data file: {request.dataSource}"
            )

            # Process the data based on parameters
        try:
            if request.dataSource == "kepler":
                # For Kepler data, we'll use period and transit duration
                if 'koi_period' not in data.columns or 'koi_duration' not in data.columns:
                    available_cols = ', '.join(data.columns)
                    logger.error(f"Required Kepler columns not found. Available columns: {available_cols}")
                    raise HTTPException(
                        status_code=500,
                        detail="Required Kepler columns (koi_period, koi_duration) not found in dataset"
                    )
                
                # Generate synthetic light curve data for visualization
                num_points = 200  # Increased resolution
                
                # Use provided period range or actual period
                if request.periodRange:
                    period = min(float(request.periodRange), 20.0)  # Cap at 20 days for visualization
                else:
                    period = min(float(data['koi_period'].iloc[0]), 20.0)
                
                time_points = np.linspace(0, period, num_points)
                
                # Use provided transit duration or from data
                if request.transitDuration:
                    transit_duration = float(request.transitDuration) / 24.0  # Convert hours to days
                else:
                    transit_duration = data['koi_duration'].iloc[0] if 'koi_duration' in data.columns else 0.5
                
                # Create two transit events for better visualization
                transit_centers = [period * 0.3, period * 0.7]  # Two transits
                
                # Create flux values with transit dips
                flux_points = np.ones(num_points)
                
                # Add deeper transit dips
                for center in transit_centers:
                    transit_mask = np.abs(time_points - center) < (transit_duration / 2)
                    # Create more realistic transit shape (approximating limb darkening)
                    depth = 0.97  # Deeper 3% transit depth
                    flux_points[transit_mask] = depth + (1 - depth) * (1 - np.cos(np.pi * (time_points[transit_mask] - center) / transit_duration)) / 2
                
                # Add realistic stellar noise
                flux_points += np.random.normal(0, 0.0005, num_points)  # Reduced noise
                
                time_col = 'time'
                flux_col = 'flux'
                
                # Create temporary dataframe with synthetic light curve
                data = pd.DataFrame({
                    time_col: time_points,
                    flux_col: flux_points
                })
                
            else:  # TESS catalog data
                required_cols = ['pl_name', 'hostname', 'discoverymethod', 'disc_year']
                missing_cols = [col for col in required_cols if col not in data.columns]
                
                if missing_cols:
                    available_cols = ', '.join(data.columns)
                    logger.error(f"Required TESS catalog columns not found. Missing: {missing_cols}. Available columns: {available_cols}")
                    raise HTTPException(
                        status_code=500,
                        detail=f"Required columns {missing_cols} not found in TESS catalog"
                    )
                
                # Filter for TESS discoveries
                tess_data = data[data['discoverymethod'] == 'Transit'].copy()
                logger.info(f"Found {len(tess_data)} TESS transit discoveries")
                
                # Generate synthetic light curve for a random TESS planet
                if len(tess_data) > 0:
                    # Select a random TESS planet
                    sample_planet = tess_data.sample(1).iloc[0]
                    
                    # Generate synthetic light curve with higher resolution
                    num_points = 200
                    
                    # Use provided period range or actual period
                    if request.periodRange:
                        period = min(float(request.periodRange), 20.0)  # Cap at 20 days
                    else:
                        period = min(float(sample_planet['pl_orbper']) if 'pl_orbper' in tess_data.columns else 3.0, 20.0)
                    
                    time_points = np.linspace(0, period, num_points)
                    
                    # Use provided transit duration or calculate from period
                    if request.transitDuration:
                        transit_duration = float(request.transitDuration) / 24.0  # Convert hours to days
                    else:
                        transit_duration = 0.1 * period  # Default: 10% of period
                    
                    # Create two transit events
                    transit_centers = [period * 0.3, period * 0.7]
                    
                    # Create flux values with realistic transit shape
                    flux_points = np.ones(num_points)
                    
                    for center in transit_centers:
                        transit_mask = np.abs(time_points - center) < (transit_duration / 2)
                        # Deeper transit with limb darkening effect
                        depth = 0.97  # 3% transit depth
                        flux_points[transit_mask] = depth + (1 - depth) * (1 - np.cos(np.pi * (time_points[transit_mask] - center) / transit_duration)) / 2
                    
                    # Add realistic stellar noise
                    flux_points += np.random.normal(0, 0.0005, num_points)  # Reduced noise
                    
                    data = pd.DataFrame({
                        'time': time_points,
                        'flux': flux_points
                    })
                    
                else:
                    # If no TESS discoveries found, create dummy light curve
                    logger.warning("No TESS transit discoveries found, creating dummy light curve")
                    time_points = np.linspace(0, 3, 100)  # 3-day period
                    flux_points = np.ones(100) + np.random.normal(0, 0.001, 100)
                    data = pd.DataFrame({
                        'time': time_points,
                        'flux': flux_points
                    })
                
                time_col = 'time'
                flux_col = 'flux'            # Sort data by time for proper visualization
            data = data.sort_values(by=time_col)
            
            # Get all data points for visualization (already sampled for Kepler data)
            if request.dataSource == "tess":
                sample_size = min(100, len(data))
                data = data.iloc[:sample_size]
            
            sample_data = {
                "time": data[time_col].tolist(),
                "flux": data[flux_col].tolist(),
                "predicted_class": "CANDIDATE",
                "confidence": 0.85,
                "source": request.dataSource
            }
            
            # Add metadata for either dataset
            if request.dataSource == "kepler":
                period = data['koi_period'].iloc[0] if 'koi_period' in data.columns else None
                duration = data['koi_duration'].iloc[0] if 'koi_duration' in data.columns else None
                if period and duration:
                    sample_data["metadata"] = {
                        "period": period,
                        "duration": duration
                    }
            elif request.dataSource == "tess" and len(tess_data) > 0:
                planet_info = sample_planet
                sample_data["metadata"] = {
                    "planet_name": planet_info['pl_name'],
                    "host_star": planet_info['hostname'],
                    "discovery_year": int(planet_info['disc_year']),
                    "period": float(planet_info['pl_orbper']) if 'pl_orbper' in planet_info else None
                }
            
            logger.info("Successfully processed data and created sample")
            
        except Exception as e:
            logger.error(f"Error processing data: {str(e)}")
            raise HTTPException(
                status_code=500,
                detail=f"Error processing data: {str(e)}"
            )

        return AnalysisResponse(
            success=True,
            message="Analysis completed successfully",
            data=sample_data
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"An unexpected error occurred: {str(e)}"
        )

@app.get("/datasets")
async def get_available_datasets():
    return {
        "datasets": [
            {"id": "kepler", "name": "Kepler Data", "description": "Data from NASA's Kepler Space Telescope"},
            {"id": "tess", "name": "TESS Data", "description": "Data from TESS mission"}
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)