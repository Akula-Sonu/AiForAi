"""
Diagnostics API Routes - Endpoints for model diagnostics and export.
"""

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional, Dict, Any
import os

from app.database.connection import get_db
from app.database.models import Experiment, Dataset
from app.services.model_export import model_export_service
from app.core.diagnostics import run_diagnostics

router = APIRouter(prefix="/api/diagnostics", tags=["diagnostics"])


@router.get("/experiments/{experiment_id}")
async def get_diagnostics(
    experiment_id: int,
    db: Session = Depends(get_db)
):
    """Get diagnostics for a trained experiment."""
    experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    # Get the dataset
    dataset = db.query(Dataset).filter(Dataset.id == experiment.dataset_id).first()
    
    # Build diagnostics response from stored metrics
    train_metrics = experiment.train_metrics or {}
    val_metrics = experiment.val_metrics or {}
    
    # Determine problem type from model name
    is_regression = "regressor" in experiment.model_name or "regression" in experiment.model_name
    problem_type = "regression" if is_regression else "classification"
    
    # Build issues and suggestions based on metrics
    issues = []
    suggestions = []
    
    if problem_type == "classification":
        accuracy = val_metrics.get("accuracy", 0)
        if accuracy < 0.5:
            issues.append({
                "type": "poor_performance",
                "severity": "high",
                "message": f"Accuracy ({accuracy*100:.1f}%) is below random chance"
            })
            suggestions.append({
                "priority": 1,
                "suggestion": "Try a different model or check data quality"
            })
        
        # Check for potential overfitting
        train_acc = train_metrics.get("accuracy", 0)
        if train_acc > 0 and accuracy > 0:
            overfit_gap = train_acc - accuracy
            if overfit_gap > 0.15:
                issues.append({
                    "type": "overfitting",
                    "severity": "medium",
                    "message": f"Train accuracy ({train_acc*100:.1f}%) is much higher than validation ({accuracy*100:.1f}%)"
                })
                suggestions.append({
                    "priority": 1,
                    "suggestion": "Reduce model complexity or add regularization"
                })
    else:
        r2 = val_metrics.get("r2", 0)
        if r2 < 0.3:
            issues.append({
                "type": "poor_fit",
                "severity": "high",
                "message": f"R² score ({r2:.3f}) indicates poor model fit"
            })
            suggestions.append({
                "priority": 1,
                "suggestion": "Try feature engineering or a more complex model"
            })
    
    # Get confusion matrix if available (stored during training)
    confusion_matrix = None
    if problem_type == "classification" and "confusion_matrix" in val_metrics:
        confusion_matrix = val_metrics.get("confusion_matrix")
    
    # Get predicted vs actual if available (regression)
    predicted_vs_actual = None
    if problem_type == "regression" and "predicted_vs_actual" in val_metrics:
        predicted_vs_actual = val_metrics.get("predicted_vs_actual")
    
    return {
        "experiment_id": experiment_id,
        "model_name": experiment.model_name,
        "problem_type": problem_type,
        "dataset": {
            "id": dataset.id if dataset else None,
            "filename": dataset.filename if dataset else None
        },
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "confusion_matrix": confusion_matrix,
        "predicted_vs_actual": predicted_vs_actual,
        "training_time_seconds": experiment.training_time_seconds,
        "issues": issues,
        "suggestions": suggestions,
        "created_at": experiment.created_at.isoformat() if experiment.created_at else None
    }


@router.get("/models/{experiment_id}/download")
async def download_model(
    experiment_id: int,
    db: Session = Depends(get_db)
):
    """Download a saved model file."""
    experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    # Find model file
    model_path = model_export_service.get_model_path(experiment_id)
    
    if not model_path or not os.path.exists(model_path):
        raise HTTPException(
            status_code=404, 
            detail="Model file not found. Make sure the model was saved after training."
        )
    
    filename = os.path.basename(model_path)
    return FileResponse(
        path=model_path,
        filename=filename,
        media_type="application/octet-stream"
    )


@router.get("/models")
async def list_saved_models():
    """List all saved models available for download."""
    models = model_export_service.list_saved_models()
    return {"models": models, "total": len(models)}


@router.delete("/models/{experiment_id}")
async def delete_saved_model(
    experiment_id: int,
    db: Session = Depends(get_db)
):
    """Delete a saved model."""
    deleted = model_export_service.delete_model(experiment_id)
    if deleted:
        return {"message": f"Model for experiment {experiment_id} deleted"}
    else:
        raise HTTPException(status_code=404, detail="Model not found")
