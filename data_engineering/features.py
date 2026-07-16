import pandas as pd
import sqlite3
from pathlib import Path
from config import logger, CLINICAL_BOUNDS

def compute_chronic_disease_features(df: pd.DataFrame, db_path: Path) -> pd.DataFrame:
    """
    Calculate the count of active chronic conditions and comorbidity scores 
    for each patient prior to their appointment date to prevent data leakage.
    """
    logger.info("Computing patient chronic disease and comorbidity scores...")
    conn = sqlite3.connect(str(db_path))
    
    # Load all medical history records
    query = """
        SELECT patient_id, condition_name, diagnosis_date, severity, is_chronic 
        FROM medical_history;
    """
    history_df = pd.read_sql_query(query, conn)
    conn.close()
    
    # Map conditions to their risk weights (from generator metadata)
    risk_weights = {
        "Congestive Heart Failure": 0.9,
        "Chronic Kidney Disease": 0.8,
        "Coronary Artery Disease": 0.7,
        "COPD": 0.6,
        "Type 2 Diabetes": 0.5,
        "Hypertension": 0.4,
        "Asthma": 0.3,
        "Osteoarthritis": 0.2,
        "Hypothyroidism": 0.1,
        "Depression": 0.1
    }
    history_df["weight"] = history_df["condition_name"].map(risk_weights).fillna(0.1)
    
    # Severity multiplier
    severity_map = {"Mild": 1.0, "Moderate": 1.5, "Severe": 2.0}
    history_df["severity_mult"] = history_df["severity"].map(severity_map).fillna(1.0)
    history_df["weighted_risk"] = history_df["weight"] * history_df["severity_mult"]
    
    # Convert dates to datetime objects
    history_df["diagnosis_date"] = pd.to_datetime(history_df["diagnosis_date"])
    df_temp = df.copy()
    df_temp["appointment_date_dt"] = pd.to_datetime(df_temp["appointment_date"])
    
    # To run this without loops, we join df_temp and history_df on patient_id
    # then filter records where diagnosis_date <= appointment_date
    merged = pd.merge(
        df_temp[["appointment_id", "patient_id", "appointment_date_dt"]],
        history_df[["patient_id", "diagnosis_date", "weighted_risk", "is_chronic"]],
        on="patient_id",
        how="left"
    )
    
    # Keep only diagnoses that happened BEFORE or ON the appointment date
    valid_history = merged[merged["diagnosis_date"] <= merged["appointment_date_dt"]]
    
    # Group by appointment_id and aggregate
    history_features = valid_history.groupby("appointment_id").agg(
        chronic_disease_count=("is_chronic", "sum"),
        comorbidity_score=("weighted_risk", "sum")
    ).reset_index()
    
    # Join features back to the main DataFrame
    df = pd.merge(df, history_features, on="appointment_id", how="left")
    
    # Fill NaN values (for patients with no history or no conditions prior to appointment)
    df["chronic_disease_count"] = df["chronic_disease_count"].fillna(0).astype(int)
    df["comorbidity_score"] = df["comorbidity_score"].fillna(0.0)
    
    return df

def compute_vital_stability_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate a clinical Vital Stability Score from 0 to 100 based on 
    systolic/diastolic blood pressure, heart rate, temp, SpO2, and respiratory rate.
    """
    b = CLINICAL_BOUNDS
    
    # Systolic BP deviation
    sys_dev = (df["blood_pressure_systolic"] - b["blood_pressure_systolic"]["normal_max"]).clip(lower=0) + \
              (b["blood_pressure_systolic"]["normal_min"] - df["blood_pressure_systolic"]).clip(lower=0)
              
    # Diastolic BP deviation
    dia_dev = (df["blood_pressure_diastolic"] - b["blood_pressure_diastolic"]["normal_max"]).clip(lower=0) + \
              (b["blood_pressure_diastolic"]["normal_min"] - df["blood_pressure_diastolic"]).clip(lower=0)
              
    # Heart rate deviation
    hr_dev = (df["heart_rate"] - b["heart_rate"]["normal_max"]).clip(lower=0) + \
             (b["heart_rate"]["normal_min"] - df["heart_rate"]).clip(lower=0)
             
    # Temperature deviation
    temp_dev = (df["temperature"] - b["temperature"]["normal_max"]).clip(lower=0) + \
               (b["temperature"]["normal_min"] - df["temperature"]).clip(lower=0)
               
    # Oxygen saturation deviation (below normal_min, e.g. 95%)
    spo2_dev = (b["oxygen_saturation"]["normal_min"] - df["oxygen_saturation"]).clip(lower=0)
    
    # Respiratory rate deviation
    rr_dev = (df["respiratory_rate"] - b["respiratory_rate"]["normal_max"]).clip(lower=0) + \
             (b["respiratory_rate"]["normal_min"] - df["respiratory_rate"]).clip(lower=0)
             
    # Weights for penalty subtraction
    penalty = (0.3 * sys_dev + 
               0.5 * dia_dev + 
               0.8 * hr_dev + 
               20.0 * temp_dev + 
               12.0 * spo2_dev + 
               3.0 * rr_dev)
               
    df["vital_stability_score"] = (100.0 - penalty).clip(lower=0.0, upper=100.0)
    return df

def compute_lifestyle_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a composite lifestyle risk score based on smoking, drinking, and physical activity."""
    smoking_map = {
        "Everyday smoker": 3.0,
        "Occasional smoker": 1.5,
        "Former smoker": 1.0,
        "Never smoked": 0.0
    }
    alcohol_map = {
        "Heavy drinker": 3.0,
        "Social drinker": 1.0,
        "Non-drinker": 0.0
    }
    activity_map = {
        "Sedentary": 3.0,
        "Lightly active": 2.0,
        "Moderately active": 1.0,
        "Very active": 0.0
    }
    
    smoking_val = df["smoking_status"].map(smoking_map).fillna(0.0)
    alcohol_val = df["alcohol_consumption"].map(alcohol_map).fillna(0.0)
    activity_val = df["physical_activity"].map(activity_map).fillna(0.0)
    
    df["lifestyle_risk_score"] = smoking_val + alcohol_val + activity_val
    return df

def compute_health_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """Compute an overall health risk score based on age, BMI, and lifestyle risk."""
    # Age risk component
    age_risk = df["age"].apply(lambda x: 3.0 if x > 75 else (2.0 if x > 60 else (1.0 if x > 40 else 0.0)))
    
    # BMI risk component
    bmi_risk = df["bmi"].apply(lambda x: 3.0 if x > 35 else (1.5 if x > 30 else (1.0 if x > 25 or x < 18.5 else 0.0)))
    
    # Lifestyle risk mapping
    lifestyle_comp = df["lifestyle_risk_score"].apply(lambda x: 3.0 if x > 6.0 else (1.5 if x > 3.0 else 0.0))
    
    df["health_risk_score"] = age_risk + bmi_risk + lifestyle_comp
    return df

def compute_emergency_risk_indicator(df: pd.DataFrame) -> pd.DataFrame:
    """Identify acute high-risk patients arriving under emergency with unstable vitals."""
    is_emergency = df["appointment_priority"] == "Emergency"
    unstable_vitals = (df["oxygen_saturation"] < 92.0) | (df["blood_pressure_systolic"] > 180) | (df["respiratory_rate"] > 24)
    
    df["emergency_risk_indicator"] = (is_emergency & unstable_vitals).astype(int)
    return df

def engineer_all_features(df: pd.DataFrame, db_path: Path) -> pd.DataFrame:
    """Execute the full clinical feature engineering pipeline on the dataset."""
    logger.info("Executing comprehensive feature engineering...")
    
    # Apply engineering modules
    df = compute_chronic_disease_features(df, db_path)
    df = compute_vital_stability_score(df)
    df = compute_lifestyle_risk_score(df)
    df = compute_health_risk_score(df)
    df = compute_emergency_risk_indicator(df)
    
    logger.info(f"Feature engineering completed. Columns: {list(df.columns)}")
    return df
