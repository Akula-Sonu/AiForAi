"""
Model Registry - Contains all 18 supported ML algorithms with their configurations.
"""

from typing import Dict, Any, Optional, Type, Callable
from dataclasses import dataclass
from enum import Enum


class ModelCategory(str, Enum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    CLUSTERING = "clustering"
    NLP = "nlp"
    TIME_SERIES = "time_series"
    ANOMALY_DETECTION = "anomaly_detection"


@dataclass
class ModelConfig:
    """Configuration for a registered model."""
    name: str
    display_name: str
    category: ModelCategory
    module: str  # Full module path for import
    class_name: str  # Class name to instantiate
    default_params: Dict[str, Any]
    description: str
    supports_early_stopping: bool = False
    requires_gpu: bool = False
    min_samples: int = 100
    handles_categorical: bool = False
    handles_missing: bool = False


# ============================================
# MODEL REGISTRY - All 18 Algorithms
# ============================================

MODEL_REGISTRY: Dict[str, ModelConfig] = {
    
    # ================== CLASSIFICATION (5) ==================
    
    "logistic_regression": ModelConfig(
        name="logistic_regression",
        display_name="Logistic Regression",
        category=ModelCategory.CLASSIFICATION,
        module="sklearn.linear_model",
        class_name="LogisticRegression",
        default_params={
            "C": 1.0,
            "max_iter": 1000,
            "solver": "lbfgs",
            "class_weight": "balanced"
        },
        description="Linear baseline for binary/multi-class classification. Fast and interpretable.",
        min_samples=50
    ),
    
    "random_forest_classifier": ModelConfig(
        name="random_forest_classifier",
        display_name="Random Forest Classifier",
        category=ModelCategory.CLASSIFICATION,
        module="sklearn.ensemble",
        class_name="RandomForestClassifier",
        default_params={
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_split": 5,
            "class_weight": "balanced",
            "n_jobs": -1
        },
        description="Robust tree ensemble for classification. Handles non-linear patterns well.",
        handles_missing=True
    ),
    
    "xgboost_classifier": ModelConfig(
        name="xgboost_classifier",
        display_name="XGBoost Classifier",
        category=ModelCategory.CLASSIFICATION,
        module="xgboost",
        class_name="XGBClassifier",
        default_params={
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
            "use_label_encoder": False
        },
        description="Gradient boosting for high accuracy. Best for structured data.",
        supports_early_stopping=True,
        handles_missing=True
    ),
    
    "lightgbm_classifier": ModelConfig(
        name="lightgbm_classifier",
        display_name="LightGBM Classifier",
        category=ModelCategory.CLASSIFICATION,
        module="lightgbm",
        class_name="LGBMClassifier",
        default_params={
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "class_weight": "balanced",
            "verbosity": -1
        },
        description="Fast gradient boosting. Excellent for large datasets.",
        supports_early_stopping=True,
        handles_categorical=True,
        handles_missing=True
    ),
    
    "catboost_classifier": ModelConfig(
        name="catboost_classifier",
        display_name="CatBoost Classifier",
        category=ModelCategory.CLASSIFICATION,
        module="catboost",
        class_name="CatBoostClassifier",
        default_params={
            "iterations": 100,
            "depth": 6,
            "learning_rate": 0.1,
            "verbose": False,
            "auto_class_weights": "Balanced"
        },
        description="Best for categorical features. Minimal preprocessing needed.",
        supports_early_stopping=True,
        handles_categorical=True,
        handles_missing=True
    ),
    
    # ================== REGRESSION (5) ==================
    
    "linear_regression": ModelConfig(
        name="linear_regression",
        display_name="Linear Regression",
        category=ModelCategory.REGRESSION,
        module="sklearn.linear_model",
        class_name="LinearRegression",
        default_params={},
        description="Simple linear baseline. Fast and interpretable.",
        min_samples=30
    ),
    
    "ridge_regression": ModelConfig(
        name="ridge_regression",
        display_name="Ridge Regression",
        category=ModelCategory.REGRESSION,
        module="sklearn.linear_model",
        class_name="Ridge",
        default_params={
            "alpha": 1.0
        },
        description="Linear regression with L2 regularization. Prevents overfitting.",
        min_samples=30
    ),
    
    "lasso_regression": ModelConfig(
        name="lasso_regression",
        display_name="Lasso Regression",
        category=ModelCategory.REGRESSION,
        module="sklearn.linear_model",
        class_name="Lasso",
        default_params={
            "alpha": 1.0,
            "max_iter": 1000
        },
        description="Linear regression with L1 regularization. Feature selection built-in.",
        min_samples=30
    ),
    
    "random_forest_regressor": ModelConfig(
        name="random_forest_regressor",
        display_name="Random Forest Regressor",
        category=ModelCategory.REGRESSION,
        module="sklearn.ensemble",
        class_name="RandomForestRegressor",
        default_params={
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_split": 5,
            "n_jobs": -1
        },
        description="Robust tree ensemble for regression. Handles non-linear patterns.",
        handles_missing=True
    ),
    
    "xgboost_regressor": ModelConfig(
        name="xgboost_regressor",
        display_name="XGBoost Regressor",
        category=ModelCategory.REGRESSION,
        module="xgboost",
        class_name="XGBRegressor",
        default_params={
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8
        },
        description="Gradient boosting for high accuracy regression.",
        supports_early_stopping=True,
        handles_missing=True
    ),
    
    # ================== CLUSTERING (3) ==================
    
    "kmeans": ModelConfig(
        name="kmeans",
        display_name="KMeans Clustering",
        category=ModelCategory.CLUSTERING,
        module="sklearn.cluster",
        class_name="KMeans",
        default_params={
            "n_clusters": 5,
            "init": "k-means++",
            "n_init": 10,
            "max_iter": 300
        },
        description="Fast clustering for spherical clusters. Requires specifying K.",
        min_samples=50
    ),
    
    "dbscan": ModelConfig(
        name="dbscan",
        display_name="DBSCAN",
        category=ModelCategory.CLUSTERING,
        module="sklearn.cluster",
        class_name="DBSCAN",
        default_params={
            "eps": 0.5,
            "min_samples": 5
        },
        description="Density-based clustering. Finds clusters of arbitrary shape.",
        min_samples=100
    ),
    
    "agglomerative": ModelConfig(
        name="agglomerative",
        display_name="Agglomerative Clustering",
        category=ModelCategory.CLUSTERING,
        module="sklearn.cluster",
        class_name="AgglomerativeClustering",
        default_params={
            "n_clusters": 5,
            "linkage": "ward"
        },
        description="Hierarchical clustering. Creates cluster tree.",
        min_samples=50
    ),
    
    # ================== NLP (3) ==================
    
    "tfidf_logistic": ModelConfig(
        name="tfidf_logistic",
        display_name="TF-IDF + Logistic Regression",
        category=ModelCategory.NLP,
        module="sklearn.linear_model",
        class_name="LogisticRegression",
        default_params={
            "C": 1.0,
            "max_iter": 1000,
            "class_weight": "balanced"
        },
        description="Classic NLP baseline. Fast and interpretable.",
        min_samples=100
    ),
    
    "distilbert": ModelConfig(
        name="distilbert",
        display_name="DistilBERT",
        category=ModelCategory.NLP,
        module="transformers",
        class_name="DistilBertForSequenceClassification",
        default_params={
            "num_labels": 2
        },
        description="Lightweight BERT. Good balance of speed and accuracy.",
        requires_gpu=True,
        min_samples=500
    ),
    
    "bert": ModelConfig(
        name="bert",
        display_name="BERT",
        category=ModelCategory.NLP,
        module="transformers",
        class_name="BertForSequenceClassification",
        default_params={
            "num_labels": 2
        },
        description="State-of-the-art NLP model. Highest accuracy.",
        requires_gpu=True,
        min_samples=1000
    ),
    
    # ================== TIME SERIES (1) ==================
    
    "prophet": ModelConfig(
        name="prophet",
        display_name="Prophet",
        category=ModelCategory.TIME_SERIES,
        module="prophet",
        class_name="Prophet",
        default_params={
            "yearly_seasonality": True,
            "weekly_seasonality": True,
            "daily_seasonality": False
        },
        description="Facebook's time series forecasting. Handles seasonality automatically.",
        min_samples=100
    ),
    
    # ================== ANOMALY DETECTION (1) ==================
    
    "isolation_forest": ModelConfig(
        name="isolation_forest",
        display_name="Isolation Forest",
        category=ModelCategory.ANOMALY_DETECTION,
        module="sklearn.ensemble",
        class_name="IsolationForest",
        default_params={
            "n_estimators": 100,
            "contamination": 0.1,
            "random_state": 42
        },
        description="Anomaly detection via isolation. Works well on high-dimensional data.",
        min_samples=100
    ),
}


def get_model_config(model_name: str) -> Optional[ModelConfig]:
    """Get configuration for a model by name."""
    return MODEL_REGISTRY.get(model_name)


def get_models_by_category(category: ModelCategory) -> Dict[str, ModelConfig]:
    """Get all models in a category."""
    return {name: config for name, config in MODEL_REGISTRY.items() 
            if config.category == category}


def get_model_class(model_name: str):
    """
    Dynamically import and return the model class.
    
    Args:
        model_name: Name of the model in registry
        
    Returns:
        The model class ready for instantiation
    """
    config = MODEL_REGISTRY.get(model_name)
    if not config:
        raise ValueError(f"Unknown model: {model_name}")
    
    import importlib
    module = importlib.import_module(config.module)
    return getattr(module, config.class_name)


def create_model(model_name: str, params: Optional[Dict[str, Any]] = None):
    """
    Create an instance of a model with given parameters.
    
    Args:
        model_name: Name of the model in registry
        params: Optional parameters to override defaults
        
    Returns:
        Instantiated model
    """
    config = MODEL_REGISTRY.get(model_name)
    if not config:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Merge default params with provided params
    final_params = {**config.default_params}
    if params:
        final_params.update(params)
    
    model_class = get_model_class(model_name)
    return model_class(**final_params)


def list_all_models() -> Dict[str, Dict[str, Any]]:
    """Return a summary of all registered models."""
    return {
        name: {
            "display_name": config.display_name,
            "category": config.category.value,
            "description": config.description,
            "supports_early_stopping": config.supports_early_stopping,
            "handles_categorical": config.handles_categorical,
            "handles_missing": config.handles_missing
        }
        for name, config in MODEL_REGISTRY.items()
    }
