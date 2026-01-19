import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple
from app.core.dataset_analyzer import DatasetAnalyzer


class ProblemTypeDetector:
    """Detect the ML problem type based on dataset and target column analysis."""
    
    PROBLEM_TYPES = {
        "binary_classification": "Binary Classification (2 classes)",
        "multiclass_classification": "Multi-class Classification (3+ classes)",
        "regression": "Regression (continuous values)",
        "clustering": "Clustering (no target)",
        "time_series": "Time Series Forecasting",
        "anomaly_detection": "Anomaly Detection",
        "nlp_classification": "Text Classification (NLP)",
        "nlp_regression": "Text Regression (NLP)"
    }
    
    def __init__(self, file_path: str, target_column: Optional[str] = None):
        self.file_path = file_path
        self.target_column = target_column
        self.analyzer = DatasetAnalyzer(file_path)
        self.df = self.analyzer.df
        self.analysis = self.analyzer.analyze()
    
    def detect(self) -> Dict[str, Any]:
        """
        Detect the problem type based on data characteristics.
        
        Returns:
            Dictionary with problem type, confidence, and reasoning.
        """
        # If no target specified, try to auto-detect or suggest clustering
        if not self.target_column:
            suggested = self.analysis.get("suggested_target")
            if suggested:
                self.target_column = suggested
            else:
                return {
                    "problem_type": "clustering",
                    "display_name": self.PROBLEM_TYPES["clustering"],
                    "confidence": 0.7,
                    "reasoning": "No target column specified or detected. Clustering is recommended.",
                    "target_column": None,
                    "suggestions": ["KMeans", "DBSCAN", "Agglomerative"]
                }
        
        # Check if target column exists
        if self.target_column not in self.df.columns:
            return {
                "problem_type": "unknown",
                "display_name": "Unknown",
                "confidence": 0.0,
                "reasoning": f"Target column '{self.target_column}' not found in dataset.",
                "target_column": self.target_column,
                "suggestions": []
            }
        
        target_series = self.df[self.target_column]
        target_meta = self.analysis["column_metadata"].get(self.target_column, {})
        
        # Check for time series
        if self._is_time_series():
            return {
                "problem_type": "time_series",
                "display_name": self.PROBLEM_TYPES["time_series"],
                "confidence": 0.85,
                "reasoning": "Dataset has datetime index/column. Time series forecasting recommended.",
                "target_column": self.target_column,
                "suggestions": ["Prophet"]
            }
        
        # Check for text/NLP
        if self._has_text_features():
            return self._detect_nlp_problem(target_series, target_meta)
        
        # Check target type
        target_type = target_meta.get("type", "unknown")
        unique_count = target_series.nunique()
        total_count = len(target_series.dropna())
        unique_ratio = unique_count / total_count if total_count > 0 else 0
        
        # Regression: continuous numeric values
        if target_type == "numeric" and unique_ratio > 0.1 and unique_count > 20:
            return {
                "problem_type": "regression",
                "display_name": self.PROBLEM_TYPES["regression"],
                "confidence": 0.9,
                "reasoning": f"Target '{self.target_column}' is numeric with {unique_count} unique values ({unique_ratio*100:.1f}% unique).",
                "target_column": self.target_column,
                "suggestions": ["LinearRegression", "Ridge", "RandomForestRegressor", "XGBoostRegressor"]
            }
        
        # Binary classification
        if unique_count == 2:
            return {
                "problem_type": "binary_classification",
                "display_name": self.PROBLEM_TYPES["binary_classification"],
                "confidence": 0.95,
                "reasoning": f"Target '{self.target_column}' has exactly 2 unique values.",
                "target_column": self.target_column,
                "class_distribution": target_series.value_counts().to_dict(),
                "suggestions": ["LogisticRegression", "RandomForestClassifier", "XGBoostClassifier", "LightGBMClassifier"]
            }
        
        # Multi-class classification
        if unique_count > 2 and unique_count <= 50:
            return {
                "problem_type": "multiclass_classification",
                "display_name": self.PROBLEM_TYPES["multiclass_classification"],
                "confidence": 0.85,
                "reasoning": f"Target '{self.target_column}' has {unique_count} unique classes.",
                "target_column": self.target_column,
                "class_distribution": target_series.value_counts().head(10).to_dict(),
                "suggestions": ["RandomForestClassifier", "XGBoostClassifier", "LightGBMClassifier", "CatBoostClassifier"]
            }
        
        # Anomaly detection (very low positive rate)
        if unique_count == 2:
            value_counts = target_series.value_counts()
            min_ratio = value_counts.min() / value_counts.sum()
            if min_ratio < 0.05:  # Less than 5% minority
                return {
                    "problem_type": "anomaly_detection",
                    "display_name": self.PROBLEM_TYPES["anomaly_detection"],
                    "confidence": 0.75,
                    "reasoning": f"Highly imbalanced classes (minority: {min_ratio*100:.1f}%). Consider anomaly detection.",
                    "target_column": self.target_column,
                    "suggestions": ["IsolationForest", "XGBoostClassifier"]
                }
        
        # Default to classification for low cardinality
        return {
            "problem_type": "multiclass_classification",
            "display_name": self.PROBLEM_TYPES["multiclass_classification"],
            "confidence": 0.6,
            "reasoning": f"Target has {unique_count} unique values. Defaulting to classification.",
            "target_column": self.target_column,
            "suggestions": ["RandomForestClassifier", "XGBoostClassifier"]
        }
    
    def _is_time_series(self) -> bool:
        """Check if dataset appears to be time series data."""
        # Check for datetime columns
        for col, meta in self.analysis["column_metadata"].items():
            if meta.get("type") == "datetime":
                # Check if it could be an index
                if self.df[col].is_monotonic_increasing or self.df[col].is_monotonic_decreasing:
                    return True
        return False
    
    def _has_text_features(self) -> bool:
        """Check if dataset has significant text features."""
        text_cols = [col for col, meta in self.analysis["column_metadata"].items() 
                     if meta.get("type") == "text"]
        return len(text_cols) > 0
    
    def _detect_nlp_problem(self, target_series: pd.Series, target_meta: Dict) -> Dict[str, Any]:
        """Detect NLP problem type."""
        target_type = target_meta.get("type", "unknown")
        unique_count = target_series.nunique()
        
        if target_type == "numeric" and unique_count > 20:
            return {
                "problem_type": "nlp_regression",
                "display_name": self.PROBLEM_TYPES["nlp_regression"],
                "confidence": 0.8,
                "reasoning": "Text features detected with numeric target. NLP regression recommended.",
                "target_column": self.target_column,
                "suggestions": ["TF-IDF + Ridge", "DistilBERT"]
            }
        else:
            return {
                "problem_type": "nlp_classification",
                "display_name": self.PROBLEM_TYPES["nlp_classification"],
                "confidence": 0.85,
                "reasoning": f"Text features detected with {unique_count} classes. Text classification recommended.",
                "target_column": self.target_column,
                "suggestions": ["TF-IDF + LogisticRegression", "DistilBERT", "BERT"]
            }


def detect_problem_type(file_path: str, target_column: Optional[str] = None) -> Dict[str, Any]:
    """Convenience function to detect problem type."""
    detector = ProblemTypeDetector(file_path, target_column)
    return detector.detect()
