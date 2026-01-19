"""
Model Verification Script
Run this to verify your downloaded model works correctly.

Usage:
    python verify_model.py model_file.joblib test_data.csv target_column
"""

import sys
import joblib
import pandas as pd
import numpy as np

def verify_model(model_path: str, test_data_path: str = None, target_column: str = None):
    """
    Verify a downloaded model file.
    
    Args:
        model_path: Path to the .joblib model file
        test_data_path: Optional path to test CSV file
        target_column: Name of the target column in test data
    """
    print(f"\n{'='*50}")
    print("AI For AI - Model Verification")
    print(f"{'='*50}\n")
    
    # Step 1: Load the model
    print(f"[1] Loading model from: {model_path}")
    try:
        model = joblib.load(model_path)
        print(f"    ✅ Model loaded successfully!")
        print(f"    Model type: {type(model).__name__}")
    except Exception as e:
        print(f"    ❌ Failed to load model: {e}")
        return False
    
    # Step 2: Check model attributes
    print(f"\n[2] Checking model attributes...")
    if hasattr(model, 'get_params'):
        print(f"    ✅ Model has get_params() method")
        params = model.get_params()
        print(f"    Parameters: {list(params.keys())[:5]}...")
    
    if hasattr(model, 'feature_names_in_'):
        print(f"    ✅ Model has feature names")
        print(f"    Features: {list(model.feature_names_in_)[:5]}...")
    
    # Step 3: Test prediction (if test data provided)
    if test_data_path:
        print(f"\n[3] Testing predictions on: {test_data_path}")
        try:
            df = pd.read_csv(test_data_path)
            
            if target_column and target_column in df.columns:
                X = df.drop(columns=[target_column])
                y = df[target_column]
            else:
                X = df
                y = None
            
            # Make predictions
            predictions = model.predict(X)
            print(f"    ✅ Predictions successful!")
            print(f"    Sample predictions: {predictions[:5]}")
            
            # Calculate accuracy/r2 if we have labels
            if y is not None:
                if hasattr(model, 'predict_proba'):
                    # Classification
                    accuracy = (predictions == y).mean()
                    print(f"    Accuracy: {accuracy*100:.2f}%")
                else:
                    # Regression
                    r2 = 1 - (np.sum((y - predictions)**2) / np.sum((y - y.mean())**2))
                    print(f"    R² Score: {r2:.4f}")
                    
        except Exception as e:
            print(f"    ❌ Prediction failed: {e}")
            return False
    else:
        print(f"\n[3] No test data provided. Skipping prediction test.")
        print(f"    To test: python verify_model.py model.joblib test.csv target_col")
    
    print(f"\n{'='*50}")
    print("✅ Model verification complete!")
    print(f"{'='*50}\n")
    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_model.py model_file.joblib [test_data.csv] [target_column]")
        print("\nExample:")
        print("  python verify_model.py my_model.joblib")
        print("  python verify_model.py my_model.joblib test.csv close")
        sys.exit(1)
    
    model_path = sys.argv[1]
    test_data = sys.argv[2] if len(sys.argv) > 2 else None
    target_col = sys.argv[3] if len(sys.argv) > 3 else None
    
    success = verify_model(model_path, test_data, target_col)
    sys.exit(0 if success else 1)
