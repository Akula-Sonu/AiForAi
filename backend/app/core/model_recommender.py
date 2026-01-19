"""
Model Recommender - Suggests best models based on dataset characteristics.
"""

from typing import Dict, Any, List, Optional
from app.models.registry import MODEL_REGISTRY, ModelConfig, ModelCategory, get_models_by_category
from app.core.problem_detector import ProblemTypeDetector


class ModelRecommender:
    """Recommend the best ML models based on dataset characteristics."""
    
    def __init__(self, file_path: str, target_column: Optional[str] = None):
        self.file_path = file_path
        self.target_column = target_column
        self.detector = ProblemTypeDetector(file_path, target_column)
        self.problem_info = self.detector.detect()
        self.analysis = self.detector.analysis
    
    def recommend(self, top_n: int = 3) -> Dict[str, Any]:
        """
        Get top N model recommendations based on dataset.
        
        Returns:
            Dictionary with recommendations and reasoning.
        """
        problem_type = self.problem_info["problem_type"]
        row_count = self.analysis["row_count"]
        column_count = self.analysis["column_count"]
        
        # Get base recommendations from problem type
        base_models = self._get_models_for_problem_type(problem_type)
        
        # Score and rank models
        scored_models = []
        for model_name, config in base_models.items():
            score, reasons = self._score_model(model_name, config, row_count, column_count)
            scored_models.append({
                "model_name": model_name,
                "display_name": config.display_name,
                "description": config.description,
                "score": score,
                "reasons": reasons,
                "default_params": config.default_params,
                "supports_early_stopping": config.supports_early_stopping
            })
        
        # Sort by score
        scored_models.sort(key=lambda x: x["score"], reverse=True)
        
        return {
            "problem_type": problem_type,
            "problem_display": self.problem_info["display_name"],
            "target_column": self.target_column,
            "dataset_info": {
                "rows": row_count,
                "columns": column_count,
                "structure": self.analysis["structure_type"]
            },
            "recommendations": scored_models[:top_n],
            "all_compatible": scored_models
        }
    
    def _get_models_for_problem_type(self, problem_type: str) -> Dict[str, ModelConfig]:
        """Map problem type to compatible models."""
        
        mapping = {
            "binary_classification": ModelCategory.CLASSIFICATION,
            "multiclass_classification": ModelCategory.CLASSIFICATION,
            "regression": ModelCategory.REGRESSION,
            "clustering": ModelCategory.CLUSTERING,
            "time_series": ModelCategory.TIME_SERIES,
            "anomaly_detection": ModelCategory.ANOMALY_DETECTION,
            "nlp_classification": ModelCategory.NLP,
            "nlp_regression": ModelCategory.NLP
        }
        
        category = mapping.get(problem_type)
        if category:
            return get_models_by_category(category)
        
        # Default to classification
        return get_models_by_category(ModelCategory.CLASSIFICATION)
    
    def _score_model(self, model_name: str, config: ModelConfig, 
                     row_count: int, column_count: int) -> tuple:
        """
        Score a model based on dataset characteristics.
        
        Returns:
            (score, list of reasons)
        """
        score = 50  # Base score
        reasons = []
        
        # Dataset size considerations
        if row_count < 1000:
            # Small dataset - prefer simpler models
            if "logistic" in model_name or "linear" in model_name or "ridge" in model_name:
                score += 20
                reasons.append("Simple model ideal for small dataset")
            elif "forest" in model_name:
                score += 15
                reasons.append("Random Forest works well even on small data")
            elif "xgboost" in model_name or "lightgbm" in model_name:
                score -= 5
                reasons.append("Gradient boosting may overfit on small datasets")
        elif row_count < 10000:
            # Medium dataset
            if "forest" in model_name:
                score += 15
                reasons.append("Random Forest excellent for medium datasets")
            elif "xgboost" in model_name:
                score += 20
                reasons.append("XGBoost optimal for medium-sized data")
        else:
            # Large dataset
            if "lightgbm" in model_name:
                score += 25
                reasons.append("LightGBM fastest for large datasets")
            elif "xgboost" in model_name:
                score += 20
                reasons.append("XGBoost scales well to large data")
            elif "catboost" in model_name:
                score += 18
                reasons.append("CatBoost efficient on large datasets")
        
        # Check for categorical features
        cat_columns = sum(1 for meta in self.analysis["column_metadata"].values() 
                         if meta.get("type") == "categorical")
        if cat_columns > column_count * 0.3:  # >30% categorical
            if config.handles_categorical:
                score += 15
                reasons.append(f"Handles {cat_columns} categorical features natively")
            if "catboost" in model_name:
                score += 10
                reasons.append("CatBoost specializes in categorical data")
        
        # Check for missing values
        total_missing = sum(meta.get("missing_pct", 0) 
                           for meta in self.analysis["column_metadata"].values())
        if total_missing > 10:
            if config.handles_missing:
                score += 10
                reasons.append("Handles missing values automatically")
        
        # Check class imbalance (for classification)
        if "classification" in self.problem_info.get("problem_type", ""):
            if "class_distribution" in self.problem_info:
                dist = list(self.problem_info["class_distribution"].values())
                if len(dist) >= 2:
                    imbalance = max(dist) / min(dist)
                    if imbalance > 5:
                        if "xgboost" in model_name or "lightgbm" in model_name:
                            score += 10
                            reasons.append(f"Handles class imbalance (ratio: {imbalance:.1f}:1)")
        
        # Early stopping bonus
        if config.supports_early_stopping:
            score += 5
            reasons.append("Supports early stopping for efficiency")
        
        return score, reasons


def recommend_models(file_path: str, target_column: Optional[str] = None, top_n: int = 3) -> Dict[str, Any]:
    """Convenience function to get model recommendations."""
    recommender = ModelRecommender(file_path, target_column)
    return recommender.recommend(top_n)
