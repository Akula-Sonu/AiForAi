"""
Diagnostics Engine - Analyze model performance and detect issues.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, mean_squared_error, r2_score
)


class DiagnosticsEngine:
    """Engine for diagnosing model performance issues."""
    
    def __init__(self, y_true, y_pred, y_pred_proba=None, problem_type: str = "classification"):
        """
        Initialize diagnostics engine.
        
        Args:
            y_true: True labels/values
            y_pred: Predicted labels/values
            y_pred_proba: Predicted probabilities (for classification)
            problem_type: 'classification' or 'regression'
        """
        self.y_true = np.array(y_true)
        self.y_pred = np.array(y_pred)
        self.y_pred_proba = np.array(y_pred_proba) if y_pred_proba is not None else None
        self.problem_type = problem_type
        self.issues = []
        self.suggestions = []
    
    def run_diagnostics(self) -> Dict[str, Any]:
        """Run all diagnostics and return results."""
        if self.problem_type == "classification":
            return self._diagnose_classification()
        else:
            return self._diagnose_regression()
    
    def _diagnose_classification(self) -> Dict[str, Any]:
        """Diagnose classification model issues."""
        
        # Confusion matrix
        cm = confusion_matrix(self.y_true, self.y_pred)
        classes = np.unique(np.concatenate([self.y_true, self.y_pred]))
        
        # Class distribution
        unique, counts = np.unique(self.y_true, return_counts=True)
        class_dist = dict(zip(unique.tolist(), counts.tolist()))
        
        # Check for class imbalance
        if len(counts) >= 2:
            imbalance_ratio = max(counts) / min(counts)
            if imbalance_ratio > 3:
                self.issues.append({
                    "type": "class_imbalance",
                    "severity": "high" if imbalance_ratio > 10 else "medium",
                    "message": f"Class imbalance detected (ratio: {imbalance_ratio:.1f}:1)",
                    "details": f"The majority class has {max(counts)} samples while minority has {min(counts)}"
                })
                self.suggestions.append({
                    "type": "class_imbalance",
                    "priority": 1,
                    "suggestion": "Apply SMOTE oversampling or use class_weight='balanced'",
                    "code_hint": "from imblearn.over_sampling import SMOTE"
                })
        
        # Check for overfitting indicators
        # (would need train metrics to compare, simplified here)
        accuracy = np.mean(self.y_true == self.y_pred)
        if accuracy < 0.5:
            self.issues.append({
                "type": "poor_performance",
                "severity": "high",
                "message": f"Model accuracy ({accuracy*100:.1f}%) is below random chance",
                "details": "The model may not be learning meaningful patterns"
            })
            self.suggestions.append({
                "type": "poor_performance",
                "priority": 1,
                "suggestion": "Try a more complex model or check for data leakage",
                "code_hint": None
            })
        
        # Per-class performance
        per_class_correct = {}
        for c in classes:
            mask = self.y_true == c
            if mask.sum() > 0:
                class_acc = (self.y_pred[mask] == c).mean()
                per_class_correct[int(c)] = round(float(class_acc), 4)
                
                if class_acc < 0.3:
                    self.issues.append({
                        "type": "poor_class_performance",
                        "severity": "medium",
                        "message": f"Class {c} has very low recall ({class_acc*100:.1f}%)",
                        "details": f"Model struggles to identify this class"
                    })
        
        # ROC/AUC for binary classification
        roc_data = None
        if len(classes) == 2 and self.y_pred_proba is not None:
            if len(self.y_pred_proba.shape) > 1:
                proba = self.y_pred_proba[:, 1]
            else:
                proba = self.y_pred_proba
            fpr, tpr, _ = roc_curve(self.y_true, proba)
            roc_auc = auc(fpr, tpr)
            roc_data = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "auc": round(roc_auc, 4)
            }
        
        return {
            "problem_type": "classification",
            "confusion_matrix": cm.tolist(),
            "classes": classes.tolist(),
            "class_distribution": class_dist,
            "per_class_accuracy": per_class_correct,
            "roc_curve": roc_data,
            "issues": self.issues,
            "suggestions": self.suggestions
        }
    
    def _diagnose_regression(self) -> Dict[str, Any]:
        """Diagnose regression model issues."""
        
        # Calculate residuals
        residuals = self.y_true - self.y_pred
        
        # Basic metrics
        mse = mean_squared_error(self.y_true, self.y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(self.y_true, self.y_pred)
        
        # Check for poor R² score
        if r2 < 0.3:
            self.issues.append({
                "type": "poor_fit",
                "severity": "high",
                "message": f"Low R² score ({r2:.3f}) indicates poor model fit",
                "details": "Model explains less than 30% of variance in the data"
            })
            self.suggestions.append({
                "type": "poor_fit",
                "priority": 1,
                "suggestion": "Try feature engineering or a more complex model",
                "code_hint": None
            })
        
        # Check for heteroscedasticity (varying residual variance)
        # Simple check: compare residual variance in lower vs upper predictions
        median_pred = np.median(self.y_pred)
        lower_residual_var = np.var(residuals[self.y_pred < median_pred])
        upper_residual_var = np.var(residuals[self.y_pred >= median_pred])
        
        if lower_residual_var > 0 and upper_residual_var / lower_residual_var > 3:
            self.issues.append({
                "type": "heteroscedasticity",
                "severity": "medium",
                "message": "Residual variance increases with predictions",
                "details": "Consider log-transforming the target variable"
            })
            self.suggestions.append({
                "type": "heteroscedasticity",
                "priority": 2,
                "suggestion": "Apply log transformation to target: y = np.log1p(y)",
                "code_hint": "y_transformed = np.log1p(y)"
            })
        
        # Residual analysis
        residual_stats = {
            "mean": round(float(np.mean(residuals)), 4),
            "std": round(float(np.std(residuals)), 4),
            "min": round(float(np.min(residuals)), 4),
            "max": round(float(np.max(residuals)), 4)
        }
        
        # Predicted vs Actual data for plotting
        # Sample if too large
        n_samples = min(500, len(self.y_true))
        indices = np.random.choice(len(self.y_true), n_samples, replace=False)
        
        return {
            "problem_type": "regression",
            "r2_score": round(r2, 4),
            "rmse": round(rmse, 4),
            "residual_stats": residual_stats,
            "predicted_vs_actual": {
                "predicted": self.y_pred[indices].tolist(),
                "actual": self.y_true[indices].tolist()
            },
            "issues": self.issues,
            "suggestions": self.suggestions
        }


def run_diagnostics(y_true, y_pred, y_pred_proba=None, problem_type="classification") -> Dict[str, Any]:
    """Convenience function to run diagnostics."""
    engine = DiagnosticsEngine(y_true, y_pred, y_pred_proba, problem_type)
    return engine.run_diagnostics()
