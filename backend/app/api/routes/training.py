"""
Training API Routes - Endpoints for model training and recommendations.
"""

from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional, Dict, Any, List

from app.database.connection import get_db
from app.database.models import Dataset, Experiment
from app.core.problem_detector import detect_problem_type
from app.core.model_recommender import recommend_models
from app.core.preprocessing import PreprocessingService
from app.core.trainer import TrainingService
from app.core.dataset_analyzer import DatasetAnalyzer
from app.models.registry import list_all_models, get_model_config
from app.services.model_export import model_export_service

router = APIRouter(prefix="/api/training", tags=["training"])


# Request/Response Models
class TrainRequest(BaseModel):
    dataset_id: int
    target_column: str
    model_name: str
    hyperparams: Optional[Dict[str, Any]] = None
    test_size: float = 0.2
    save_model: bool = True  # Option to save model for download


class ProblemTypeRequest(BaseModel):
    dataset_id: int
    target_column: Optional[str] = None


# ==================== ENDPOINTS ====================

@router.get("/models")
async def get_available_models():
    """Get list of all available models."""
    return {
        "models": list_all_models(),
        "total": len(list_all_models())
    }


@router.get("/models/{model_name}")
async def get_model_details(model_name: str):
    """Get details for a specific model."""
    config = get_model_config(model_name)
    if not config:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
    
    return {
        "name": config.name,
        "display_name": config.display_name,
        "category": config.category.value,
        "description": config.description,
        "default_params": config.default_params,
        "supports_early_stopping": config.supports_early_stopping,
        "handles_categorical": config.handles_categorical,
        "handles_missing": config.handles_missing,
        "min_samples": config.min_samples,
        "requires_gpu": config.requires_gpu
    }


@router.post("/detect-problem")
async def detect_problem(
    request: ProblemTypeRequest,
    db: Session = Depends(get_db)
):
    """Detect the ML problem type for a dataset."""
    dataset = db.query(Dataset).filter(Dataset.id == request.dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        result = detect_problem_type(dataset.file_path, request.target_column)
        
        # Update dataset with problem type
        if result.get("problem_type") != "unknown":
            dataset.problem_type = result["problem_type"]
            if request.target_column:
                dataset.target_column = request.target_column
            db.commit()
        
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/recommend")
async def recommend(
    request: ProblemTypeRequest,
    db: Session = Depends(get_db)
):
    """Get model recommendations for a dataset."""
    dataset = db.query(Dataset).filter(Dataset.id == request.dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        result = recommend_models(
            dataset.file_path, 
            request.target_column or dataset.target_column,
            top_n=5
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/preprocessing/{dataset_id}")
async def get_preprocessing(
    dataset_id: int,
    target_column: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Get auto-generated preprocessing pipeline for a dataset."""
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    try:
        analyzer = DatasetAnalyzer(dataset.file_path)
        analysis = analyzer.analyze()
        
        prep_service = PreprocessingService(analysis)
        pipeline_summary = prep_service.get_preprocessing_summary(
            target_column or dataset.target_column
        )
        
        return {
            "dataset_id": dataset_id,
            "target_column": target_column or dataset.target_column,
            "pipeline": pipeline_summary
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/train")
async def train(
    request: TrainRequest,
    db: Session = Depends(get_db)
):
    """Train a model on a dataset."""
    dataset = db.query(Dataset).filter(Dataset.id == request.dataset_id).first()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    
    # Validate model exists
    model_config = get_model_config(request.model_name)
    if not model_config:
        raise HTTPException(status_code=400, detail=f"Unknown model: {request.model_name}")
    
    try:
        # Create training service
        training_service = TrainingService(
            file_path=dataset.file_path,
            target_column=request.target_column,
            model_name=request.model_name
        )
        
        # Train model
        result = training_service.train(hyperparams=request.hyperparams)
        
        if result["success"]:
            # Save experiment to database
            experiment = Experiment(
                dataset_id=request.dataset_id,
                model_name=request.model_name,
                problem_type=dataset.problem_type,
                hyperparameters=request.hyperparams or model_config.default_params,
                train_metrics=result.get("train_metrics"),
                val_metrics=result.get("val_metrics"),
                training_time_seconds=result.get("training_time_seconds"),
                status="completed"
            )
            db.add(experiment)
            db.commit()
            db.refresh(experiment)
            
            result["experiment_id"] = experiment.id
            
            # Save model for download if requested
            if request.save_model and training_service.model is not None:
                model_info = model_export_service.save_model(
                    model=training_service.model,
                    experiment_id=experiment.id,
                    model_name=request.model_name,
                    metadata={
                        "target_column": request.target_column,
                        "train_metrics": result.get("train_metrics"),
                        "val_metrics": result.get("val_metrics")
                    }
                )
                result["model_saved"] = True
                result["model_download_url"] = f"/api/diagnostics/models/{experiment.id}/download"
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/experiments")
async def list_experiments(
    dataset_id: Optional[int] = None,
    skip: int = 0,
    limit: int = 20,
    db: Session = Depends(get_db)
):
    """List training experiments."""
    query = db.query(Experiment)
    
    if dataset_id:
        query = query.filter(Experiment.dataset_id == dataset_id)
    
    experiments = query.order_by(Experiment.created_at.desc()).offset(skip).limit(limit).all()
    
    return {
        "experiments": [
            {
                "id": exp.id,
                "dataset_id": exp.dataset_id,
                "model_name": exp.model_name,
                "problem_type": exp.problem_type,
                "train_metrics": exp.train_metrics,
                "val_metrics": exp.val_metrics,
                "training_time_seconds": exp.training_time_seconds,
                "status": exp.status,
                "created_at": exp.created_at.isoformat() if exp.created_at else None
            }
            for exp in experiments
        ],
        "total": query.count()
    }


@router.get("/experiments/{experiment_id}")
async def get_experiment(
    experiment_id: int,
    db: Session = Depends(get_db)
):
    """Get experiment details."""
    experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="Experiment not found")
    
    return {
        "id": experiment.id,
        "dataset_id": experiment.dataset_id,
        "model_name": experiment.model_name,
        "problem_type": experiment.problem_type,
        "hyperparameters": experiment.hyperparameters,
        "train_metrics": experiment.train_metrics,
        "val_metrics": experiment.val_metrics,
        "training_time_seconds": experiment.training_time_seconds,
        "status": experiment.status,
        "created_at": experiment.created_at.isoformat() if experiment.created_at else None
    }
