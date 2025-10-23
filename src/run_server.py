"""
Script to run the FastAPI server.
"""
import uvicorn
import os
from pathlib import Path

if __name__ == "__main__":
    # Get the directory containing this script
    current_dir = Path(__file__).parent.absolute()
    
    # Add the parent directory to Python path
    import sys
    sys.path.append(str(current_dir.parent))
    
    # Run the server
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        workers=4
    )