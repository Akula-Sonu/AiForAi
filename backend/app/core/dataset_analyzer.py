import pandas as pd
import numpy as np
import json
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path


class DatasetAnalyzer:
    """Analyze dataset structure, types, and quality metrics."""
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.df: Optional[pd.DataFrame] = None
        self._load_data()
    
    def _load_data(self):
        """Load data from file based on extension."""
        path = Path(self.file_path)
        extension = path.suffix.lower()
        
        if extension == ".csv":
            self.df = pd.read_csv(self.file_path)
        elif extension == ".json":
            self.df = pd.read_json(self.file_path)
        elif extension == ".parquet":
            self.df = pd.read_parquet(self.file_path)
        else:
            raise ValueError(f"Unsupported file format: {extension}")
    
    def detect_column_type(self, series: pd.Series) -> str:
        """
        Detect column type: numeric, categorical, datetime, text, json, boolean.
        """
        # Check for boolean first
        if series.dtype == bool or set(series.dropna().unique()).issubset({True, False, 0, 1, "True", "False", "true", "false"}):
            return "boolean"
        
        # Numeric: already numeric dtype
        if pd.api.types.is_numeric_dtype(series):
            return "numeric"
        
        # Try parsing as numeric
        try:
            numeric_series = pd.to_numeric(series.dropna(), errors='coerce')
            valid_ratio = numeric_series.notna().sum() / len(series.dropna()) if len(series.dropna()) > 0 else 0
            if valid_ratio > 0.95:
                return "numeric"
        except:
            pass
        
        # Try parsing as datetime
        try:
            pd.to_datetime(series.dropna().head(100), infer_datetime_format=True)
            return "datetime"
        except:
            pass
        
        # Calculate string metrics
        non_null = series.dropna()
        if len(non_null) == 0:
            return "unknown"
        
        unique_ratio = series.nunique() / len(non_null)
        avg_length = non_null.astype(str).str.len().mean()
        
        # Categorical: low cardinality + short values
        if unique_ratio < 0.05 and avg_length < 50:
            return "categorical"
        
        # Text: high token count or many unique values
        if avg_length > 50 or unique_ratio > 0.5:
            return "text"
        
        # Try JSON parsing
        try:
            sample = non_null.head(10).apply(lambda x: json.loads(str(x)) if isinstance(x, str) else x)
            if all(isinstance(x, (dict, list)) for x in sample):
                return "json"
        except:
            pass
        
        # Default to categorical for remaining cases
        if unique_ratio < 0.3:
            return "categorical"
        
        return "text"
    
    def calculate_column_stats(self, series: pd.Series, col_type: str) -> Dict[str, Any]:
        """Calculate statistics for a column based on its type."""
        stats = {
            "type": col_type,
            "missing_count": int(series.isna().sum()),
            "missing_pct": round(series.isna().sum() / len(series) * 100, 2),
            "unique_count": int(series.nunique()),
            "cardinality_pct": round(series.nunique() / len(series) * 100, 2),
        }
        
        non_null = series.dropna()
        
        if col_type == "numeric":
            numeric_series = pd.to_numeric(non_null, errors='coerce').dropna()
            if len(numeric_series) > 0:
                stats.update({
                    "min": float(numeric_series.min()),
                    "max": float(numeric_series.max()),
                    "mean": round(float(numeric_series.mean()), 4),
                    "std": round(float(numeric_series.std()), 4),
                    "median": float(numeric_series.median()),
                })
        
        elif col_type == "categorical":
            value_counts = non_null.value_counts().head(10)
            stats["top_values"] = {str(k): int(v) for k, v in value_counts.items()}
        
        elif col_type == "text":
            str_series = non_null.astype(str)
            stats.update({
                "avg_length": round(str_series.str.len().mean(), 2),
                "min_length": int(str_series.str.len().min()),
                "max_length": int(str_series.str.len().max()),
            })
        
        elif col_type == "datetime":
            try:
                dt_series = pd.to_datetime(non_null, infer_datetime_format=True)
                stats.update({
                    "min_date": str(dt_series.min()),
                    "max_date": str(dt_series.max()),
                })
            except:
                pass
        
        elif col_type == "boolean":
            stats["value_counts"] = {str(k): int(v) for k, v in non_null.value_counts().items()}
        
        return stats
    
    def detect_structure_type(self) -> str:
        """Detect if dataset is structured, semi-structured, or unstructured."""
        column_types = [self.detect_column_type(self.df[col]) for col in self.df.columns]
        
        # Count type distribution
        type_counts = {}
        for t in column_types:
            type_counts[t] = type_counts.get(t, 0) + 1
        
        # Mostly numeric/categorical/datetime = structured
        structured_types = ["numeric", "categorical", "datetime", "boolean"]
        structured_count = sum(type_counts.get(t, 0) for t in structured_types)
        
        if structured_count / len(column_types) > 0.7:
            return "structured"
        elif "json" in type_counts:
            return "semi-structured"
        elif type_counts.get("text", 0) / len(column_types) > 0.5:
            return "unstructured"
        
        return "structured"
    
    def detect_target_column(self) -> Optional[str]:
        """Attempt to auto-detect target column based on common naming patterns."""
        target_patterns = [
            "target", "label", "class", "y", "outcome", "result",
            "churn", "fraud", "default", "click", "convert", "purchase"
        ]
        
        for col in self.df.columns:
            col_lower = col.lower()
            for pattern in target_patterns:
                if pattern in col_lower:
                    return col
        
        # Check for last column with low cardinality (common pattern)
        last_col = self.df.columns[-1]
        if self.df[last_col].nunique() < 20:
            return last_col
        
        return None
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform full dataset analysis.
        
        Returns:
            Comprehensive analysis report with column metadata, statistics, and quality metrics.
        """
        column_metadata = {}
        
        for col in self.df.columns:
            col_type = self.detect_column_type(self.df[col])
            col_stats = self.calculate_column_stats(self.df[col], col_type)
            column_metadata[col] = col_stats
        
        # Calculate dataset-level quality metrics
        total_missing = self.df.isna().sum().sum()
        total_cells = self.df.shape[0] * self.df.shape[1]
        
        # Detect potential issues
        issues = []
        
        # High missing values
        for col, meta in column_metadata.items():
            if meta["missing_pct"] > 30:
                issues.append({
                    "type": "high_missing",
                    "column": col,
                    "severity": "high" if meta["missing_pct"] > 50 else "medium",
                    "message": f"Column '{col}' has {meta['missing_pct']}% missing values"
                })
        
        # Class imbalance detection (for potential target columns)
        target_col = self.detect_target_column()
        if target_col and column_metadata[target_col]["type"] in ["categorical", "boolean"]:
            if "top_values" in column_metadata[target_col]:
                values = list(column_metadata[target_col]["top_values"].values())
                if len(values) >= 2:
                    imbalance_ratio = max(values) / min(values)
                    if imbalance_ratio > 3:
                        issues.append({
                            "type": "class_imbalance",
                            "column": target_col,
                            "severity": "high" if imbalance_ratio > 10 else "medium",
                            "message": f"Potential class imbalance in '{target_col}' (ratio: {imbalance_ratio:.1f}:1)"
                        })
        
        # Duplicate rows
        duplicate_count = self.df.duplicated().sum()
        if duplicate_count > 0:
            duplicate_pct = duplicate_count / len(self.df) * 100
            issues.append({
                "type": "duplicates",
                "severity": "high" if duplicate_pct > 10 else "low",
                "message": f"Found {duplicate_count} duplicate rows ({duplicate_pct:.1f}%)"
            })
        
        return {
            "row_count": len(self.df),
            "column_count": len(self.df.columns),
            "structure_type": self.detect_structure_type(),
            "suggested_target": target_col,
            "column_metadata": column_metadata,
            "quality_metrics": {
                "total_missing_pct": round(total_missing / total_cells * 100, 2) if total_cells > 0 else 0,
                "duplicate_rows": int(duplicate_count),
                "memory_usage_mb": round(self.df.memory_usage(deep=True).sum() / 1024 / 1024, 2)
            },
            "issues": issues,
            "preview": self.df.head(10).fillna("").to_dict(orient="records")
        }
