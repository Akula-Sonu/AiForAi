"""
Training Service - Train ML models with early stopping and real-time metrics.
"""

import time
import json
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Callable, List
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, classification_report
)

from app.models.registry import create_model, get_model_config, ModelCategory
from app.core.preprocessing import PreprocessingService, extract_datetime_features
from app.core.dataset_analyzer import DatasetAnalyzer


class TrainingService:
    """Service for training ML models with progress tracking."""
    
    def __init__(self, file_path: str, target_column: str, model_name: str):
        self.file_path = file_path
        self.target_column = target_column
        self.model_name = model_name
        self.model_config = get_model_config(model_name)
        
        if not self.model_config:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Load and analyze data
        self.analyzer = DatasetAnalyzer(file_path)
        self.df = self.analyzer.df
        self.analysis = self.analyzer.analyze()
        
        # Training state
        self.model = None
        self.preprocessor = None
        self.metrics = {}
        self.training_history = []
        self.is_training = False
        self.start_time = None
    
    def prepare_data(self, test_size: float = 0.2, random_state: int = 42):
        """
        Prepare data for training.
        
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # ========== VALIDATION CHECKS ==========
        
        # Check if target column exists
        if self.target_column not in self.df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in dataset. Available columns: {list(self.df.columns)}")
        
        y = self.df[self.target_column].copy()
        total_rows = len(y)
        unique_values = y.nunique()
        unique_ratio = unique_values / total_rows if total_rows > 0 else 0
        
        # Check for datetime target (common mistake)
        target_meta = self.analysis["column_metadata"].get(self.target_column, {})
        if target_meta.get("type") == "datetime":
            raise ValueError(
                f"Target column '{self.target_column}' is a DATE/DATETIME column. "
                f"Predicting dates doesn't make sense. "
                f"Please select a numeric column like 'close', 'price', or 'volume' as your target."
            )
        
        # Check for too many unique values with classification model
        if self.model_config.category == ModelCategory.CLASSIFICATION:
            if unique_ratio > 0.5:  # More than 50% unique values
                raise ValueError(
                    f"Target column '{self.target_column}' has {unique_values} unique values "
                    f"out of {total_rows} rows ({unique_ratio*100:.1f}% unique). "
                    f"This looks like a REGRESSION problem, not classification. "
                    f"Please use a regressor model like 'random_forest_regressor' or 'xgboost_regressor'."
                )
            if unique_values > 100:
                raise ValueError(
                    f"Target column '{self.target_column}' has {unique_values} classes. "
                    f"Classification with more than 100 classes is not recommended. "
                    f"If this is a continuous value, use a regression model instead."
                )
        
        # Check for regression model on categorical target
        if self.model_config.category == ModelCategory.REGRESSION:
            if target_meta.get("type") == "categorical" and unique_values <= 10:
                raise ValueError(
                    f"Target column '{self.target_column}' appears to be categorical with only {unique_values} unique values. "
                    f"You selected a regression model, but this looks like a classification problem. "
                    f"Please use a classifier model like 'random_forest_classifier' or 'logistic_regression'."
                )
        
        # ========== END VALIDATION ==========
        
        # Build preprocessing pipeline
        prep_service = PreprocessingService(self.analysis)
        pipeline_info = prep_service.build_pipeline(self.target_column)
        self.preprocessor = pipeline_info["preprocessor"]
        
        # Prepare features and target
        X = self.df.drop(columns=[self.target_column]).copy()
        
        # Extract datetime features
        datetime_cols = [col for col, meta in self.analysis["column_metadata"].items()
                        if meta.get("type") == "datetime" and col != self.target_column]
        if datetime_cols:
            X = extract_datetime_features(X, datetime_cols)
        
        # Get numeric and categorical columns
        numeric_cols = [col for col in X.columns if X[col].dtype in ['int64', 'float64']]
        cat_cols = [col for col in X.columns if X[col].dtype == 'object']
        
        # Simple preprocessing for MVP
        # Fill missing values
        for col in numeric_cols:
            X[col] = X[col].fillna(X[col].median())
        for col in cat_cols:
            X[col] = X[col].fillna('missing')
        
        # Encode categorical columns
        from sklearn.preprocessing import LabelEncoder
        for col in cat_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
        
        # Encode target if categorical
        self.label_encoder = None
        if y.dtype == 'object':
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        return X_train, X_test, y_train, y_test
    
    def train(self, 
              hyperparams: Optional[Dict[str, Any]] = None,
              test_size: float = 0.2,
              early_stopping_rounds: int = 10,
              progress_callback: Optional[Callable] = None) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            hyperparams: Custom hyperparameters (overrides defaults)
            test_size: Test set proportion
            early_stopping_rounds: Rounds for early stopping
            progress_callback: Function to call with progress updates
            
        Returns:
            Training results including metrics and model info.
        """
        self.is_training = True
        self.start_time = time.time()
        
        try:
            # Prepare data
            if progress_callback:
                progress_callback({"stage": "preparing", "message": "Preparing data..."})
            
            X_train, X_test, y_train, y_test = self.prepare_data(test_size)
            
            # Create model
            if progress_callback:
                progress_callback({"stage": "creating_model", "message": f"Creating {self.model_config.display_name}..."})
            
            self.model = create_model(self.model_name, hyperparams)
            
            # Train model
            if progress_callback:
                progress_callback({"stage": "training", "message": "Training model..."})
            
            # Handle models with eval_set for early stopping
            if self.model_config.supports_early_stopping and hasattr(self.model, 'fit'):
                if 'xgboost' in self.model_name or 'lightgbm' in self.model_name:
                    self.model.fit(
                        X_train, y_train,
                        eval_set=[(X_test, y_test)],
                        verbose=False
                    )
                elif 'catboost' in self.model_name:
                    self.model.fit(
                        X_train, y_train,
                        eval_set=(X_test, y_test),
                        verbose=False
                    )
                else:
                    self.model.fit(X_train, y_train)
            else:
                self.model.fit(X_train, y_train)
            
            # Calculate metrics
            if progress_callback:
                progress_callback({"stage": "evaluating", "message": "Calculating metrics..."})
            
            metrics = self._calculate_metrics(X_train, X_test, y_train, y_test)
            
            training_time = time.time() - self.start_time
            
            result = {
                "success": True,
                "model_name": self.model_name,
                "display_name": self.model_config.display_name,
                "target_column": self.target_column,
                "training_time_seconds": round(training_time, 2),
                "train_metrics": metrics["train"],
                "val_metrics": metrics["val"],
                "data_info": {
                    "train_samples": len(X_train),
                    "test_samples": len(X_test),
                    "features": len(X_train.columns)
                },
                "hyperparameters": hyperparams or self.model_config.default_params,
                "timestamp": datetime.now().isoformat()
            }
            
            if progress_callback:
                progress_callback({"stage": "complete", "message": "Training complete!", "result": result})
            
            return result
            
        except Exception as e:
            error_result = {
                "success": False,
                "error": str(e),
                "model_name": self.model_name,
                "timestamp": datetime.now().isoformat()
            }
            if progress_callback:
                progress_callback({"stage": "error", "message": str(e), "result": error_result})
            return error_result
        
        finally:
            self.is_training = False
    
    def _calculate_metrics(self, X_train, X_test, y_train, y_test) -> Dict[str, Any]:
        """Calculate training and validation metrics."""
        
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)
        
        category = self.model_config.category
        
        if category in [ModelCategory.CLASSIFICATION, ModelCategory.NLP]:
            return {
                "train": {
                    "accuracy": round(accuracy_score(y_train, y_train_pred), 4),
                    "precision": round(precision_score(y_train, y_train_pred, average='weighted', zero_division=0), 4),
                    "recall": round(recall_score(y_train, y_train_pred, average='weighted', zero_division=0), 4),
                    "f1": round(f1_score(y_train, y_train_pred, average='weighted', zero_division=0), 4)
                },
                "val": {
                    "accuracy": round(accuracy_score(y_test, y_test_pred), 4),
                    "precision": round(precision_score(y_test, y_test_pred, average='weighted', zero_division=0), 4),
                    "recall": round(recall_score(y_test, y_test_pred, average='weighted', zero_division=0), 4),
                    "f1": round(f1_score(y_test, y_test_pred, average='weighted', zero_division=0), 4)
                },
                "confusion_matrix": confusion_matrix(y_test, y_test_pred).tolist()
            }
        
        elif category == ModelCategory.REGRESSION:
            # Sample predictions for visualization (max 100 points)
            n_samples = min(100, len(y_test))
            indices = np.random.choice(len(y_test), n_samples, replace=False)
            
            if isinstance(y_test, np.ndarray):
                sample_actual = y_test[indices].tolist()
            else:
                sample_actual = np.array(y_test)[indices].tolist()
            sample_pred = y_test_pred[indices].tolist()
            
            return {
                "train": {
                    "mse": round(mean_squared_error(y_train, y_train_pred), 4),
                    "rmse": round(np.sqrt(mean_squared_error(y_train, y_train_pred)), 4),
                    "mae": round(mean_absolute_error(y_train, y_train_pred), 4),
                    "r2": round(r2_score(y_train, y_train_pred), 4)
                },
                "val": {
                    "mse": round(mean_squared_error(y_test, y_test_pred), 4),
                    "rmse": round(np.sqrt(mean_squared_error(y_test, y_test_pred)), 4),
                    "mae": round(mean_absolute_error(y_test, y_test_pred), 4),
                    "r2": round(r2_score(y_test, y_test_pred), 4),
                    "predicted_vs_actual": {
                        "predicted": sample_pred,
                        "actual": sample_actual
                    }
                }
            }
        
        elif category == ModelCategory.CLUSTERING:
            from sklearn.metrics import silhouette_score
            labels = self.model.labels_ if hasattr(self.model, 'labels_') else y_train_pred
            
            return {
                "train": {
                    "n_clusters": len(np.unique(labels)),
                    "silhouette": round(silhouette_score(X_train, labels), 4) if len(np.unique(labels)) > 1 else 0
                },
                "val": {}
            }
        
        else:
            return {"train": {}, "val": {}}
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions with trained model."""
        if self.model is None:
            raise ValueError("Model not trained yet")
        return self.model.predict(X)


def train_model(file_path: str, target_column: str, model_name: str,
                hyperparams: Optional[Dict] = None) -> Dict[str, Any]:
    """Convenience function to train a model."""
    service = TrainingService(file_path, target_column, model_name)
    return service.train(hyperparams)
