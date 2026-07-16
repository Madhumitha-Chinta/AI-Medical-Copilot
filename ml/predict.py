import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

from config import (
    logger, MODEL_PATH, PREPROCESSOR_PATH, FEATURES_LIST_PATH, 
    CLINICAL_BOUNDS, DB_PATH
)

# Static risk weights mapping for comorbidity score
RISK_WEIGHTS = {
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

SEVERITY_MULTIPLIER = {"Mild": 1.0, "Moderate": 1.5, "Severe": 2.0}

def load_assets() -> tuple:
    """Load serialized ML model, preprocessor pipeline, and features list."""
    try:
        model = joblib.load(MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        features_schema = joblib.load(FEATURES_LIST_PATH)
        return model, preprocessor, features_schema
    except Exception as e:
        logger.error(f"Error loading prediction assets: {str(e)}", exc_info=True)
        raise e

def compute_single_row_engineered_features(patient_data: dict) -> dict:
    """Compute all clinical composite scores for a single patient dictionary input."""
    data = patient_data.copy()
    b = CLINICAL_BOUNDS
    
    # 1. Chronic conditions comorbidity
    chronic_conditions = data.get("chronic_conditions", []) # list of tuples: (condition_name, severity)
    chronic_count = 0
    comorbidity_score = 0.0
    
    for cond_name, severity in chronic_conditions:
        chronic_count += 1
        weight = RISK_WEIGHTS.get(cond_name, 0.1)
        mult = SEVERITY_MULTIPLIER.get(severity, 1.0)
        comorbidity_score += weight * mult
        
    data["chronic_disease_count"] = chronic_count
    data["comorbidity_score"] = comorbidity_score
    
    # 2. Vital Stability Score
    sys = data["blood_pressure_systolic"]
    dia = data["blood_pressure_diastolic"]
    hr = data["heart_rate"]
    temp = data["temperature"]
    spo2 = data["oxygen_saturation"]
    rr = data["respiratory_rate"]
    
    sys_dev = max(0, sys - b["blood_pressure_systolic"]["normal_max"]) + max(0, b["blood_pressure_systolic"]["normal_min"] - sys)
    dia_dev = max(0, dia - b["blood_pressure_diastolic"]["normal_max"]) + max(0, b["blood_pressure_diastolic"]["normal_min"] - dia)
    hr_dev = max(0, hr - b["heart_rate"]["normal_max"]) + max(0, b["heart_rate"]["normal_min"] - hr)
    temp_dev = max(0.0, temp - b["temperature"]["normal_max"]) + max(0.0, b["temperature"]["normal_min"] - temp)
    spo2_dev = max(0.0, b["oxygen_saturation"]["normal_min"] - spo2)
    rr_dev = max(0, rr - b["respiratory_rate"]["normal_max"]) + max(0, b["respiratory_rate"]["normal_min"] - rr)
    
    penalty = (0.3 * sys_dev + 
               0.5 * dia_dev + 
               0.8 * hr_dev + 
               20.0 * temp_dev + 
               12.0 * spo2_dev + 
               3.0 * rr_dev)
               
    data["vital_stability_score"] = max(0.0, min(100.0, 100.0 - penalty))
    
    # 3. Lifestyle Risk Score
    smoking_map = {"Everyday smoker": 3.0, "Occasional smoker": 1.5, "Former smoker": 1.0, "Never smoked": 0.0}
    alcohol_map = {"Heavy drinker": 3.0, "Social drinker": 1.0, "Non-drinker": 0.0}
    activity_map = {"Sedentary": 3.0, "Lightly active": 2.0, "Moderately active": 1.0, "Very active": 0.0}
    
    sm_val = smoking_map.get(data.get("smoking_status", "Never smoked"), 0.0)
    al_val = alcohol_map.get(data.get("alcohol_consumption", "Non-drinker"), 0.0)
    ac_val = activity_map.get(data.get("physical_activity", "Very active"), 0.0)
    
    data["lifestyle_risk_score"] = sm_val + al_val + ac_val
    
    # 4. Health Risk Score
    age = data["age"]
    bmi = data["bmi"]
    lifestyle = data["lifestyle_risk_score"]
    
    age_risk = 3.0 if age > 75 else (2.0 if age > 60 else (1.0 if age > 40 else 0.0))
    bmi_risk = 3.0 if bmi > 35 else (1.5 if bmi > 30 else (1.0 if bmi > 25 or bmi < 18.5 else 0.0))
    lifestyle_comp = 3.0 if lifestyle > 6.0 else (1.5 if lifestyle > 3.0 else 0.0)
    
    data["health_risk_score"] = age_risk + bmi_risk + lifestyle_comp
    
    # 5. Emergency Risk Indicator
    is_emergency = data.get("appointment_priority", "Routine") == "Emergency"
    unstable_vitals = (spo2 < 92.0) or (sys > 180) or (rr > 24)
    data["emergency_risk_indicator"] = 1 if (is_emergency and unstable_vitals) else 0
    
    return data

def generate_recommendation(prob: float, data: dict) -> dict:
    """Generate clinical recommendation text, confidence levels, and alerts based on risk features."""
    emergency_indicator = data["emergency_risk_indicator"]
    spo2 = data["oxygen_saturation"]
    sys_bp = data["blood_pressure_systolic"]
    temp = data["temperature"]
    wbc = data["white_blood_cell_count"]
    
    if prob >= 0.70 or emergency_indicator == 1:
        category = "High Risk"
        rec = "IMMEDIATE HOSPITAL ADMISSION RECOMMENDED. Patient presents with high physiological risk. Notify the on-call medical team, establish intravenous access, and prepare an inpatient bed."
        actions = [
            "Order continuous cardiorespiratory monitoring.",
            "If SpO2 < 92% (Current: {:.1f}%), administer supplemental oxygen via nasal cannula.".format(spo2),
            "Evaluate for sepsis criteria if Temp > 38°C (Current: {:.1f}°C) or WBC > 11 (Current: {:.1f}).".format(temp, wbc),
            "Initiate immediate specialty consult (e.g. Cardiology for Chest Pain)."
        ]
        color = "red"
    elif prob >= 0.30:
        category = "Moderate Risk"
        rec = "CLINICAL OBSERVATION UNIT PLACEMENT RECOMMENDED. Place the patient in a 24-hour observation unit. Re-evaluate vital signs, repeat lab tests in 4 hours, and determine whether outpatient discharge or inpatient admission is appropriate."
        actions = [
            "Monitor vitals every 2 hours.",
            "Follow up on blood culture and lab tests.",
            "Verify patient has safe transportation and support at home in case of discharge."
        ]
        color = "orange"
    else:
        category = "Low Risk"
        rec = "OUTPATIENT MANAGEMENT APPROPRIATE. Safe for outpatient discharge. Provide clear discharge instructions, prescribe symptomatic medications, and schedule a follow-up appointment within 48 to 72 hours."
        actions = [
            "Instruct patient on warning signs (chest pain, shortness of breath, fever).",
            "Provide written prescriptions and instructions.",
            "Log outpatient consultation details in the system."
        ]
        color = "green"
        
    confidence = float(np.round(2 * abs(prob - 0.5) * 100, 2))
    
    # Specific clinical alerts
    alerts = []
    if spo2 < 92.0:
        alerts.append("CRITICAL ALERT: Patient SpO2 of {:.1f}% is below safe limits.".format(spo2))
    if sys_bp > 180:
        alerts.append("HYPERTENSIVE URGENCY: Systolic BP of {} mmHg is extremely elevated.".format(sys_bp))
    if temp > 38.5:
        alerts.append("FEBRILE ALERT: Patient Temp of {:.1f}°C indicates high fever.".format(temp))
    if wbc > 15.0 or wbc < 3.0:
        alerts.append("HEMATOLOGY ALERT: Abnormal WBC count of {:.1f} K/uL.".format(wbc))
        
    return {
        "risk_probability": float(prob),
        "risk_category": category,
        "color": color,
        "recommendation": rec,
        "actions": actions,
        "confidence_score": confidence,
        "alerts": alerts
    }

def predict_patient(patient_data: dict) -> dict:
    """
    Take raw patient input, engineer features, run preprocessing, 
    and output predicted probability, category, and clinical recommendations.
    """
    logger.info("Executing prediction pipeline for a single patient...")
    
    # 1. Load ML assets
    model, preprocessor, features_schema = load_assets()
    
    # 2. Engineer features for single patient
    featured_patient = compute_single_row_engineered_features(patient_data)
    
    # Convert to DataFrame
    all_features = features_schema["all_input_features"]
    df = pd.DataFrame([featured_patient])
    
    # Reorder columns to match features list exactly
    X_df = df[all_features]
    
    # 3. Preprocess
    X_transformed = preprocessor.transform(X_df)
    
    # 4. Predict
    prob = model.predict_proba(X_transformed)[0, 1]
    
    # 5. Generate clinical report
    report = generate_recommendation(prob, featured_patient)
    report["engineered_features"] = {
        "chronic_disease_count": int(featured_patient["chronic_disease_count"]),
        "comorbidity_score": float(featured_patient["comorbidity_score"]),
        "vital_stability_score": float(np.round(featured_patient["vital_stability_score"], 2)),
        "lifestyle_risk_score": float(featured_patient["lifestyle_risk_score"]),
        "health_risk_score": float(featured_patient["health_risk_score"]),
        "emergency_risk_indicator": int(featured_patient["emergency_risk_indicator"])
    }
    
    logger.info(f"Prediction complete. Admission Probability: {prob:.4f} ({report['risk_category']})")
    return report

if __name__ == "__main__":
    # Test sample patient
    test_patient = {
        "age": 68,
        "gender": "Male",
        "blood_type": "O+",
        "insurance_provider": "Blue Cross",
        "smoking_status": "Everyday smoker",
        "alcohol_consumption": "Social drinker",
        "physical_activity": "Sedentary",
        "appointment_priority": "Emergency",
        "primary_symptom": "Chest Pain",
        "doctor_specialty": "Cardiologist",
        "blood_pressure_systolic": 172,
        "blood_pressure_diastolic": 98,
        "heart_rate": 115,
        "temperature": 37.1,
        "oxygen_saturation": 91.5,
        "respiratory_rate": 22,
        "bmi": 32.4,
        "blood_sugar": 145.0,
        "creatinine": 1.4,
        "white_blood_cell_count": 9.2,
        "hemoglobin": 13.1,
        "platelets": 290.0,
        "crp": 22.0,
        "chronic_conditions": [("Hypertension", "Moderate"), ("Coronary Artery Disease", "Mild")]
    }
    
    res = predict_patient(test_patient)
    print(res)
