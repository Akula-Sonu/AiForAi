"""
Model Export Service - Save and export trained models.
"""

import os
import joblib
import json
from datetime import datetime
from typing import Dict, Any, Optional
from pathlib import Path

from app.config import settings


class ModelExportService:
    """Service for saving and exporting trained models."""
    
    def __init__(self):
        self.models_dir = Path(settings.STORAGE_PATH) / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
    
    def save_model(self, model, experiment_id: int, model_name: str, 
                   metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Save a trained model to disk.
        
        Args:
            model: Trained sklearn/xgboost/etc model
            experiment_id: ID of the experiment
            model_name: Name of the model type
            metadata: Additional metadata to save
            
        Returns:
            Dictionary with file path and details
        """
        # Create filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"model_{experiment_id}_{model_name}_{timestamp}.joblib"
        filepath = self.models_dir / filename
        
        # Save model
        joblib.dump(model, filepath)
        
        # Save metadata
        meta_filename = f"model_{experiment_id}_{model_name}_{timestamp}_meta.json"
        meta_filepath = self.models_dir / meta_filename
        
        meta_data = {
            "experiment_id": experiment_id,
            "model_name": model_name,
            "saved_at": datetime.now().isoformat(),
            "file_path": str(filepath),
            "file_size_bytes": os.path.getsize(filepath),
            **(metadata or {})
        }
        
        with open(meta_filepath, 'w') as f:
            json.dump(meta_data, f, indent=2)
        
        return {
            "model_path": str(filepath),
            "metadata_path": str(meta_filepath),
            "filename": filename,
            "file_size_bytes": os.path.getsize(filepath)
        }
    
    def load_model(self, filepath: str):
        """Load a saved model from disk."""
        return joblib.load(filepath)
    
    def get_model_path(self, experiment_id: int) -> Optional[str]:
        """Get the path to a saved model by experiment ID."""
        for file in self.models_dir.glob(f"model_{experiment_id}_*.joblib"):
            return str(file)
        return None
    
    def list_saved_models(self) -> list:
        """List all saved models."""
        models = []
        for meta_file in self.models_dir.glob("*_meta.json"):
            with open(meta_file, 'r') as f:
                meta = json.load(f)
                models.append(meta)
        return models
    
    def delete_model(self, experiment_id: int) -> bool:
        """Delete a saved model and its metadata."""
        deleted = False
        for file in self.models_dir.glob(f"model_{experiment_id}_*"):
            file.unlink()
            deleted = True
        return deleted


# Singleton instance
model_export_service = ModelExportService()
