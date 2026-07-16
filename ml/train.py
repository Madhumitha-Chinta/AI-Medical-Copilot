import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import GridSearchCV

from config import logger, MODEL_PATH, CV_FOLDS, HYPERPARAMETER_TUNING
from data_engineering.etl import run_etl_pipeline

# Dictionary of model configurations. Optional imports (xgboost, lightgbm) are wrapped in try-except blocks.
MODELS = {
    "Logistic Regression": {
        "class": LogisticRegression(max_iter=1000, random_state=42),
        "params": {"C": [0.01, 0.1, 1.0, 10.0]}
    },
    "Decision Tree": {
        "class": DecisionTreeClassifier(random_state=42),
        "params": {"max_depth": [5, 10, 15, None], "min_samples_split": [2, 5, 10]}
    },
    "Random Forest": {
        "class": RandomForestClassifier(random_state=42),
        "params": {"n_estimators": [100, 200], "max_depth": [8, 12, None]}
    },
    "Gradient Boosting": {
        "class": GradientBoostingClassifier(random_state=42),
        "params": {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]}
    }
}

# Graceful detection of XGBoost
try:
    from xgboost import XGBClassifier
    MODELS["XGBoost"] = {
        "class": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
        "params": {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "max_depth": [3, 5, 7]}
    }
    logger.info("XGBoost detected and added to modeling suite.")
except ImportError:
    logger.warning("XGBoost is not available. Skipping XGBoost.")

# Graceful detection of LightGBM
try:
    from lightgbm import LGBMClassifier
    MODELS["LightGBM"] = {
        "class": LGBMClassifier(random_state=42, verbose=-1),
        "params": {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "max_depth": [3, 6, -1]}
    }
    logger.info("LightGBM detected and added to modeling suite.")
except ImportError:
    logger.warning("LightGBM is not available. Skipping LightGBM.")

def train_and_evaluate_models() -> dict:
    """Run model training, tuning, evaluation, auto-selection, and serialization."""
    logger.info("Starting model training and evaluation process...")
    
    # 1. Run ETL to get preprocessed arrays
    X_train, X_test, y_train, y_test, full_df = run_etl_pipeline()
    
    model_results = {}
    best_f1 = -1.0
    best_model_name = None
    best_estimator = None
    
    comparison_table = []
    
    for name, config in MODELS.items():
        logger.info(f"Training and tuning model: {name}")
        estimator = config["class"]
        params = config["params"]
        
        try:
            if HYPERPARAMETER_TUNING:
                grid = GridSearchCV(
                    estimator, params, cv=CV_FOLDS, scoring='f1', n_jobs=-1
                )
                grid.fit(X_train, y_train)
                model = grid.best_estimator_
                best_params = grid.best_params_
                cv_score = grid.best_score_
                logger.info(f"Grid search complete for {name}. Best params: {best_params}, Best CV F1: {cv_score:.4f}")
            else:
                model = estimator
                model.fit(X_train, y_train)
                cv_score = 0.0
                best_params = {}
                
            # Predictions
            y_pred = model.predict(X_test)
            # Try to get probabilities for ROC-AUC
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                y_prob = y_pred
                
            # Calculate metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            auc = roc_auc_score(y_test, y_prob)
            
            logger.info(f"Model {name} test metrics -> F1: {f1:.4f}, AUC: {auc:.4f}, Accuracy: {acc:.4f}")
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred).tolist()
            
            model_results[name] = {
                "test_f1": float(f1),
                "test_auc": float(auc),
                "test_accuracy": float(acc),
                "test_precision": float(prec),
                "test_recall": float(rec),
                "confusion_matrix": cm,
                "best_params": best_params,
                "cv_f1_score": float(cv_score)
            }
            
            comparison_table.append({
                "Model": name,
                "Accuracy": f"{acc:.4f}",
                "Precision": f"{prec:.4f}",
                "Recall": f"{rec:.4f}",
                "F1-Score": f"{f1:.4f}",
                "ROC-AUC": f"{auc:.4f}"
            })
            
            # Auto-select best model based on F1-Score (balances precision and recall for clinical safety)
            if f1 > best_f1:
                best_f1 = f1
                best_model_name = name
                best_estimator = model
                
        except Exception as e:
            logger.error(f"Error during training of {name}: {str(e)}", exc_info=True)
            
    if best_estimator is not None:
        logger.info(f"Auto-selected Best Model: {best_model_name} (Test F1: {best_f1:.4f})")
        # Save best model
        joblib.dump(best_estimator, MODEL_PATH)
        logger.info(f"Saved best model estimator to {MODEL_PATH}")
        
        # Save training comparison stats for dashboard
        stats_path = MODEL_PATH.parent / "model_comparison.json"
        metrics_dict = {
            "best_model_name": best_model_name,
            "comparison": comparison_table,
            "results": model_results,
            "y_test": y_test.tolist()
        }
        with open(stats_path, "w") as f:
            json.dump(metrics_dict, f, indent=4)
        logger.info(f"Saved comparison stats to {stats_path}")
    else:
        logger.error("No model was trained successfully.")
        
    return model_results

if __name__ == "__main__":
    train_and_evaluate_models()
