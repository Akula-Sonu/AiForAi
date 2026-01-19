from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from typing import List, Optional

from app.database.connection import get_db
from app.database.models import Dataset
from app.core.dataset_analyzer import DatasetAnalyzer

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("/")
async def list_datasets(
    skip: int = 0,
    limit: int = 20,
    db: Session = Depends(get_db)
):
    """List all uploaded datasets."""
    datasets = db.query(Dataset).order_by(Dataset.upload_time.desc()).offset(skip).limit(limit).all()
    
    return {
        "datasets": [
            {
                "id": ds.id,
                "filename": ds.filename,
                "row_count": ds.row_count,
                "column_count": ds.column_count,
                "structure_type": ds.structure_type,
                "problem_type": ds.problem_type,
                "target_column": ds.target_column,
                "upload_time": ds.upload_time.isoformat() if ds.upload_time else None
            }
            for ds in datasets
        ],
        "total": db.query(Dataset).count()
    }


@router.get("/{dataset_id}")
async def get_dataset(
    dataset_id: int,
    db: Session = Depends(get_db)
):
    """Get dataset details by ID."""
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    return {
        "id": dataset.id,
        "filename": dataset.filename,
        "file_path": dataset.file_path,
        "file_size": dataset.file_size,
        "structure_type": dataset.structure_type,
        "column_metadata": dataset.column_metadata,
        "row_count": dataset.row_count,
        "column_count": dataset.column_count,
        "problem_type": dataset.problem_type,
        "target_column": dataset.target_column,
        "upload_time": dataset.upload_time.isoformat() if dataset.upload_time else None
    }


@router.get("/{dataset_id}/analysis")
async def get_dataset_analysis(
    dataset_id: int,
    db: Session = Depends(get_db)
):
    """
    Get full dataset analysis including preview, stats, and quality metrics.
    Re-analyzes the file to get fresh data.
    """
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        analyzer = DatasetAnalyzer(dataset.file_path)
        analysis = analyzer.analyze()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset file not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    
    return {
        "dataset_id": dataset_id,
        "filename": dataset.filename,
        **analysis
    }


@router.patch("/{dataset_id}")
async def update_dataset(
    dataset_id: int,
    problem_type: Optional[str] = None,
    target_column: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Update dataset metadata (problem type, target column)."""
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    if problem_type:
        valid_types = ["classification", "regression", "clustering", "time_series", "anomaly_detection", "nlp"]
        if problem_type not in valid_types:
            raise HTTPException(status_code=400, detail=f"Invalid problem type. Valid: {valid_types}")
        dataset.problem_type = problem_type
    
    if target_column:
        if dataset.column_metadata and target_column not in dataset.column_metadata:
            raise HTTPException(status_code=400, detail=f"Column '{target_column}' not found in dataset")
        dataset.target_column = target_column
    
    db.commit()
    db.refresh(dataset)
    
    return {
        "success": True,
        "dataset_id": dataset.id,
        "problem_type": dataset.problem_type,
        "target_column": dataset.target_column
    }


@router.delete("/{dataset_id}")
async def delete_dataset(
    dataset_id: int,
    db: Session = Depends(get_db)
):
    """Delete a dataset and its file."""
    from app.services.storage import storage
    
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    # Delete file
    try:
        storage.delete_file(dataset.file_path)
    except:
        pass  # File may already be deleted
    
    # Delete database record
    db.delete(dataset)
    db.commit()
    
    return {"success": True, "message": f"Dataset {dataset_id} deleted"}
