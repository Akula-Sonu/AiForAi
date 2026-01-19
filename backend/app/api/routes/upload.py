from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session
from typing import List
import os

from app.database.connection import get_db
from app.database.models import Dataset
from app.services.storage import storage
from app.core.dataset_analyzer import DatasetAnalyzer
from app.config import settings

router = APIRouter(prefix="/api/upload", tags=["upload"])


@router.post("/")
async def upload_file(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload a dataset file (CSV, JSON, or Parquet).
    
    Returns:
        Dataset ID and basic file information.
    """
    # Validate file extension
    filename = file.filename
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    
    if extension not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}"
        )
    
    # Read file content
    content = await file.read()
    
    # Validate file size
    if len(content) > settings.MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE // (1024*1024)}MB"
        )
    
    # Save file to storage
    try:
        file_path = storage.save_file(content, filename)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    
    # Analyze dataset
    try:
        analyzer = DatasetAnalyzer(file_path)
        analysis = analyzer.analyze()
    except Exception as e:
        # Clean up file if analysis fails
        storage.delete_file(file_path)
        raise HTTPException(status_code=400, detail=f"Failed to analyze file: {str(e)}")
    
    # Create database record
    dataset = Dataset(
        filename=filename,
        file_path=file_path,
        file_size=len(content),
        structure_type=analysis["structure_type"],
        column_metadata=analysis["column_metadata"],
        row_count=analysis["row_count"],
        column_count=analysis["column_count"],
        target_column=analysis["suggested_target"]
    )
    
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    
    return {
        "success": True,
        "dataset_id": dataset.id,
        "filename": filename,
        "row_count": analysis["row_count"],
        "column_count": analysis["column_count"],
        "structure_type": analysis["structure_type"],
        "suggested_target": analysis["suggested_target"],
        "preview": analysis["preview"][:5],  # Return first 5 rows for quick preview
        "issues": analysis["issues"]
    }


@router.get("/formats")
async def get_supported_formats():
    """Get list of supported file formats."""
    return {
        "formats": settings.ALLOWED_EXTENSIONS,
        "max_size_mb": settings.MAX_UPLOAD_SIZE // (1024 * 1024)
    }
