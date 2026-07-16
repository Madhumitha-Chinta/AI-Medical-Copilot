import sqlite3
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from config import (
    logger, DB_PATH, CLINICAL_BOUNDS, TARGET_COL, 
    NUMERICAL_FEATURES, CATEGORICAL_FEATURES, ENGINEERED_FEATURES,
    PREPROCESSOR_PATH, FEATURES_LIST_PATH
)
from data_engineering.features import engineer_all_features

def extract_data(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Extract patient data from relational SQLite database via SQL join query."""
    logger.info(f"Extracting clinical records from database: {db_path}")
    conn = sqlite3.connect(str(db_path))
    
    query = """
        SELECT 
            p.patient_id,
            p.first_name,
            p.last_name,
            p.age,
            p.gender,
            p.blood_type,
            p.insurance_provider,
            p.smoking_status,
            p.alcohol_consumption,
            p.physical_activity,
            a.appointment_id,
            a.appointment_date,
            a.appointment_priority,
            a.primary_symptom,
            doc.specialty AS doctor_specialty,
            v.blood_pressure_systolic,
            v.blood_pressure_diastolic,
            v.heart_rate,
            v.temperature,
            v.oxygen_saturation,
            v.respiratory_rate,
            v.bmi,
            l.blood_sugar,
            l.creatinine,
            l.white_blood_cell_count,
            l.hemoglobin,
            l.platelets,
            l.crp,
            COALESCE(adm.admitted, 0) AS admitted
        FROM appointments a
        JOIN patients p ON a.patient_id = p.patient_id
        JOIN doctors doc ON a.doctor_id = doc.doctor_id
        LEFT JOIN vital_signs v ON a.patient_id = v.patient_id AND DATE(a.appointment_date) = DATE(v.recording_time)
        LEFT JOIN lab_reports l ON a.appointment_id = l.appointment_id
        LEFT JOIN admissions adm ON a.patient_id = adm.patient_id AND DATE(a.appointment_date) = DATE(adm.admission_date)
    """
    
    df = pd.read_sql_query(query, conn)
    conn.close()
    logger.info(f"Extracted {len(df)} records from database successfully.")
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate data ranges and clean invalid records or outliers."""
    logger.info("Cleaning extracted clinical data...")
    df = df.copy()
    
    # Drop duplicates if any
    initial_shape = df.shape[0]
    df = df.drop_duplicates(subset=["appointment_id"])
    if df.shape[0] < initial_shape:
        logger.info(f"Dropped {initial_shape - df.shape[0]} duplicate appointment records.")
        
    # Standardize categoricals
    categorical_cols = ["gender", "blood_type", "insurance_provider", "smoking_status", 
                        "alcohol_consumption", "physical_activity", "appointment_priority", 
                        "primary_symptom", "doctor_specialty"]
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            
    # Clean numerical clinical bounds to prevent database noise
    for feature, bounds in CLINICAL_BOUNDS.items():
        if feature in df.columns:
            # Impute values outside physical limits with NaN first, then we can impute properly
            invalid_mask = (df[feature] < bounds["min"]) | (df[feature] > bounds["max"])
            if invalid_mask.sum() > 0:
                logger.warning(f"Feature '{feature}' has {invalid_mask.sum()} out-of-bounds values. Replacing with NaN.")
                df.loc[invalid_mask, feature] = np.nan
                
    # Impute continuous columns using pandas median to ensure feature engineering runs cleanly
    for feature, bounds in CLINICAL_BOUNDS.items():
        if feature in df.columns:
            if df[feature].isna().sum() > 0:
                median_val = df[feature].median()
                if pd.isna(median_val):
                    median_val = bounds["default"]
                df[feature] = df[feature].fillna(median_val)
                
    logger.info("Clinical data cleaning completed.")
    return df

def run_etl_pipeline(db_path: Path = DB_PATH) -> tuple:
    """
    Execute full ETL pipeline: extraction, cleaning, feature engineering, 
    preprocessing pipeline creation, and data splitting.
    """
    logger.info("Running entire ETL pipeline...")
    
    # 1. Extract
    df_raw = extract_data(db_path)
    
    # 2. Clean
    df_cleaned = clean_data(df_raw)
    
    # 3. Feature Engineer
    df_featured = engineer_all_features(df_cleaned, db_path)
    
    # Define model features (Note: exclude metadata and target)
    # Categorical features used in modeling (must exclude 'admission_type' since it is post-admission)
    model_categorical = [c for c in CATEGORICAL_FEATURES if c in df_featured.columns and c != "admission_type"]
    model_numerical = NUMERICAL_FEATURES + ENGINEERED_FEATURES
    
    # Split features and target
    X = df_featured[model_numerical + model_categorical]
    y = df_featured[TARGET_COL].astype(int)
    
    logger.info(f"Target distribution: {y.value_counts(normalize=True).to_dict()}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Create preprocessing pipeline
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, model_numerical),
            ('cat', categorical_transformer, model_categorical)
        ]
    )
    
    # Fit and transform training data
    logger.info("Fitting and transforming data with preprocessor pipeline...")
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    
    # Save the fitted preprocessor
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    
    # Save the schema feature names
    features_schema = {
        "numerical": model_numerical,
        "categorical": model_categorical,
        "all_input_features": model_numerical + model_categorical
    }
    joblib.dump(features_schema, FEATURES_LIST_PATH)
    
    logger.info(f"Fitted preprocessor saved to {PREPROCESSOR_PATH}")
    logger.info(f"Feature lists saved to {FEATURES_LIST_PATH}")
    logger.info("ETL Pipeline completed successfully.")
    
    return X_train_transformed, X_test_transformed, y_train, y_test, df_featured

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, full_df = run_etl_pipeline()
