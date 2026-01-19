"""
Preprocessing Service - Build automated preprocessing pipelines.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer


class PreprocessingService:
    """Build automated preprocessing pipelines based on dataset analysis."""
    
    def __init__(self, analysis: Dict[str, Any]):
        """
        Initialize with dataset analysis.
        
        Args:
            analysis: Output from DatasetAnalyzer.analyze()
        """
        self.analysis = analysis
        self.column_metadata = analysis["column_metadata"]
        self.transformers = []
        self.feature_names = []
    
    def build_pipeline(self, target_column: Optional[str] = None) -> Dict[str, Any]:
        """
        Build a preprocessing pipeline based on column types.
        
        Args:
            target_column: Column to exclude from feature processing
            
        Returns:
            Dictionary with pipeline config and sklearn objects.
        """
        numeric_cols = []
        categorical_cols = []
        text_cols = []
        datetime_cols = []
        
        for col_name, meta in self.column_metadata.items():
            if target_column and col_name == target_column:
                continue
            
            col_type = meta.get("type", "unknown")
            
            if col_type == "numeric":
                numeric_cols.append(col_name)
            elif col_type == "categorical" or col_type == "boolean":
                categorical_cols.append(col_name)
            elif col_type == "text":
                text_cols.append(col_name)
            elif col_type == "datetime":
                datetime_cols.append(col_name)
        
        # Build transformers list
        transformers = []
        pipeline_config = {
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "text_columns": text_cols,
            "datetime_columns": datetime_cols,
            "steps": []
        }
        
        # Numeric pipeline: impute + scale
        if numeric_cols:
            numeric_transformer = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])
            transformers.append(('numeric', numeric_transformer, numeric_cols))
            pipeline_config["steps"].append({
                "name": "Numeric Processing",
                "columns": numeric_cols,
                "operations": ["Median imputation", "Standard scaling"]
            })
        
        # Categorical pipeline: impute + one-hot encode
        if categorical_cols:
            # Determine encoding strategy based on cardinality
            low_card_cols = []
            high_card_cols = []
            
            for col in categorical_cols:
                meta = self.column_metadata.get(col, {})
                cardinality = meta.get("unique_count", 0)
                if cardinality <= 10:
                    low_card_cols.append(col)
                else:
                    high_card_cols.append(col)
            
            if low_card_cols:
                cat_transformer = Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
                ])
                transformers.append(('categorical', cat_transformer, low_card_cols))
                pipeline_config["steps"].append({
                    "name": "Categorical Processing (Low Cardinality)",
                    "columns": low_card_cols,
                    "operations": ["Fill missing with 'missing'", "One-hot encoding"]
                })
            
            if high_card_cols:
                # For high cardinality, just impute (tree models can handle)
                high_card_transformer = Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='constant', fill_value='missing'))
                ])
                transformers.append(('high_cardinality', high_card_transformer, high_card_cols))
                pipeline_config["steps"].append({
                    "name": "Categorical Processing (High Cardinality)",
                    "columns": high_card_cols,
                    "operations": ["Fill missing (label encoding for tree models)"]
                })
        
        # Text pipeline: TF-IDF
        if text_cols:
            # Only use first text column for now
            text_col = text_cols[0]
            pipeline_config["steps"].append({
                "name": "Text Processing",
                "columns": [text_col],
                "operations": ["TF-IDF vectorization (max 5000 features)"]
            })
            pipeline_config["text_vectorizer"] = {
                "column": text_col,
                "max_features": 5000
            }
        
        # Datetime: extract features
        if datetime_cols:
            pipeline_config["steps"].append({
                "name": "Datetime Feature Extraction",
                "columns": datetime_cols,
                "operations": ["Extract year, month, day, day_of_week, is_weekend"]
            })
        
        # Build column transformer
        preprocessor = None
        if transformers:
            preprocessor = ColumnTransformer(
                transformers=transformers,
                remainder='drop'
            )
        
        return {
            "config": pipeline_config,
            "preprocessor": preprocessor,
            "target_column": target_column
        }
    
    def get_preprocessing_summary(self, target_column: Optional[str] = None) -> Dict[str, Any]:
        """Get a human-readable summary of preprocessing steps."""
        pipeline_info = self.build_pipeline(target_column)
        return pipeline_info["config"]


def extract_datetime_features(df: pd.DataFrame, datetime_cols: List[str]) -> pd.DataFrame:
    """
    Extract datetime features from columns.
    
    Args:
        df: DataFrame with datetime columns
        datetime_cols: List of datetime column names
        
    Returns:
        DataFrame with extracted features
    """
    result = df.copy()
    
    for col in datetime_cols:
        if col not in result.columns:
            continue
        
        dt = pd.to_datetime(result[col], errors='coerce')
        
        result[f"{col}_year"] = dt.dt.year
        result[f"{col}_month"] = dt.dt.month
        result[f"{col}_day"] = dt.dt.day
        result[f"{col}_dayofweek"] = dt.dt.dayofweek
        result[f"{col}_is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
        
        # Drop original datetime column
        result = result.drop(columns=[col])
    
    return result


def prepare_data(df: pd.DataFrame, analysis: Dict[str, Any], 
                 target_column: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare data for training with automatic preprocessing.
    
    Args:
        df: Raw DataFrame
        analysis: Dataset analysis from DatasetAnalyzer
        target_column: Target column name
        
    Returns:
        Tuple of (X features DataFrame, y target Series)
    """
    # Separate target
    y = df[target_column].copy()
    X = df.drop(columns=[target_column]).copy()
    
    # Extract datetime features
    datetime_cols = [col for col, meta in analysis["column_metadata"].items()
                    if meta.get("type") == "datetime" and col != target_column]
    if datetime_cols:
        X = extract_datetime_features(X, datetime_cols)
    
    # Handle text columns - use TF-IDF for first text column
    text_cols = [col for col, meta in analysis["column_metadata"].items()
                if meta.get("type") == "text" and col != target_column]
    
    return X, y
