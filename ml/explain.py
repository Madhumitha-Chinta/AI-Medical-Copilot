import shap
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from config import logger, MODELS_DIR

def get_feature_names(preprocessor) -> list:
    """Extract clean feature names from Scikit-Learn preprocessor."""
    try:
        raw_names = preprocessor.get_feature_names_out()
        clean_names = []
        for name in raw_names:
            # Strip num__ and cat__ prefixes
            if name.startswith("num__"):
                clean_names.append(name[5:])
            elif name.startswith("cat__"):
                clean_names.append(name[5:])
            else:
                clean_names.append(name)
        return clean_names
    except Exception as e:
        logger.error(f"Error getting feature names from preprocessor: {str(e)}", exc_info=True)
        # Fallback names
        return [f"Feature {i}" for i in range(100)]

def get_shap_explainer(model, background_data: np.ndarray):
    """Initialize a SHAP explainer based on the model class type."""
    model_type = type(model).__name__
    logger.info(f"Initializing SHAP explainer for model type: {model_type}")
    
    try:
        # Check if it's a tree model
        if any(tree_name in model_type for tree_name in ["RandomForest", "GradientBoosting", "XGBClassifier", "LGBMClassifier", "DecisionTree"]):
            # TreeExplainer is fast and exact
            explainer = shap.TreeExplainer(model)
        elif "LogisticRegression" in model_type:
            # LinearExplainer
            explainer = shap.LinearExplainer(model, background_data)
        else:
            # General KernelExplainer or Explainer
            # To keep it fast, we use a small sample of the background data
            sample_data = shap.kmeans(background_data, 10) if len(background_data) > 10 else background_data
            explainer = shap.KernelExplainer(model.predict_proba, sample_data)
            
        return explainer
    except Exception as e:
        logger.error(f"Failed to initialize SHAP explainer: {str(e)}", exc_info=True)
        return None

def explain_patient_prediction(model, preprocessor, patient_df: pd.DataFrame, background_data: np.ndarray) -> pd.DataFrame:
    """
    Calculate SHAP contributions for a single patient's features.
    Returns a DataFrame containing features, their values, and their SHAP values.
    """
    feature_names = get_feature_names(preprocessor)
    patient_transformed = preprocessor.transform(patient_df)
    
    # Get explainer
    explainer = get_shap_explainer(model, background_data)
    
    if explainer is not None:
        try:
            # Compute SHAP values
            shap_values = explainer(patient_transformed)
            
            # Extract SHAP array (could be 2D/3D for classifier probability outcomes)
            # Binary classifier SHAP values usually contain values for both classes (0 and 1).
            # We want class 1 (Admission).
            if hasattr(shap_values, "values"):
                vals = shap_values.values
            else:
                vals = shap_values
                
            if isinstance(vals, list):
                # For some versions, shap_values is a list for multi-class/binary
                vals = vals[1] if len(vals) > 1 else vals[0]
            elif len(vals.shape) == 3: # (samples, features, classes)
                vals = vals[:, :, 1]
            elif len(vals.shape) == 2 and vals.shape[0] == 1: # single prediction
                # Check if it has classes dimension in some formats
                if hasattr(explainer, "expected_value") and isinstance(explainer.expected_value, np.ndarray) and len(explainer.expected_value) > 1:
                    # Let's check if the dimensions match
                    pass
            
            # To be safe, let's extract the vector of SHAP values for the first (and only) sample
            # Check shape
            if len(vals.shape) == 2:
                # Shape could be (1, n_features)
                patient_shap = vals[0]
            elif len(vals.shape) == 1:
                patient_shap = vals
            else:
                # default fallback
                patient_shap = vals.ravel()[:len(feature_names)]
                
            # If shape still mismatch, truncate or pad
            if len(patient_shap) != len(feature_names):
                # Sometimes shape is (1, n_features, 2)
                if len(vals.shape) == 3 and vals.shape[0] == 1:
                    patient_shap = vals[0, :, 1]
                else:
                    patient_shap = patient_shap[:len(feature_names)]
            
            # Get actual values for patient in clean format (from preprocessed space or raw)
            # Let's map clean feature names to patient values in transformed space
            vals_transformed = patient_transformed[0]
            
            explanation_df = pd.DataFrame({
                "feature": feature_names,
                "value": vals_transformed,
                "shap_value": patient_shap
            })
            
            # Sort by absolute SHAP value to find most influential factors
            explanation_df["abs_shap"] = explanation_df["shap_value"].abs()
            explanation_df = explanation_df.sort_values(by="abs_shap", ascending=False).drop(columns=["abs_shap"])
            
            return explanation_df
            
        except Exception as e:
            logger.error(f"Error computing local SHAP values: {str(e)}", exc_info=True)
            
    # Fallback explanation if SHAP fails or is not initialized
    logger.warning("Generating fallback explanation using model coefficients/feature importances.")
    return get_model_importance_fallback(model, preprocessor, patient_transformed[0])

def get_model_importance_fallback(model, preprocessor, patient_transformed_row: np.ndarray) -> pd.DataFrame:
    """Generate mock SHAP representation using model coefficients or feature importances."""
    feature_names = get_feature_names(preprocessor)
    n_features = len(feature_names)
    
    # Check if model has feature_importances_ or coef_
    importances = np.zeros(n_features)
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = model.coef_[0]
        
    # Scale importances slightly based on patient feature value direction to resemble local impact
    # e.g., if a feature value is high and coef is positive, local impact is positive
    local_impact = importances * patient_transformed_row
    
    # Normalize to sum to something sensible or just keep raw
    explanation_df = pd.DataFrame({
        "feature": feature_names,
        "value": patient_transformed_row,
        "shap_value": local_impact
    })
    
    explanation_df["abs_impact"] = explanation_df["shap_value"].abs()
    explanation_df = explanation_df.sort_values(by="abs_impact", ascending=False).drop(columns=["abs_impact"])
    return explanation_df
