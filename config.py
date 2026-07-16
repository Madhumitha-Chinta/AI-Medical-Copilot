import logging
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "database"
DATA_ENG_DIR = BASE_DIR / "data_engineering"
ML_DIR = BASE_DIR / "ml"
UI_DIR = BASE_DIR / "ui"

# Dynamic Directory Creation
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"

LOGS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Logging Configuration
LOG_FILE = LOGS_DIR / "medical_copilot.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode='w', encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("AI_Medical_Copilot")

# Database Path
DB_PATH = BASE_DIR / "hospital.db"

# Data Generation Settings
NUM_PATIENTS = 2000
NUM_DOCTORS = 40
NUM_APPOINTMENTS = 6000
RANDOM_SEED = 42

# Clinical Normal Ranges (for validation, imputing, and risk score calculations)
CLINICAL_BOUNDS = {
    "age": {"min": 0, "max": 120, "default": 45},
    "bmi": {"min": 10, "max": 60, "default": 24.5},
    "blood_pressure_systolic": {"min": 70, "max": 220, "normal_min": 90, "normal_max": 139, "default": 120},
    "blood_pressure_diastolic": {"min": 40, "max": 140, "normal_min": 60, "normal_max": 89, "default": 80},
    "heart_rate": {"min": 30, "max": 200, "normal_min": 60, "normal_max": 100, "default": 75},
    "temperature": {"min": 34.0, "max": 43.0, "normal_min": 36.1, "normal_max": 37.2, "default": 36.8},
    "oxygen_saturation": {"min": 50, "max": 100, "normal_min": 95, "normal_max": 100, "default": 98},
    "respiratory_rate": {"min": 8, "max": 50, "normal_min": 12, "normal_max": 20, "default": 16},
    "blood_sugar": {"min": 50, "max": 400, "normal_min": 70, "normal_max": 140, "default": 95},
    "white_blood_cell_count": {"min": 1.0, "max": 50.0, "normal_min": 4.5, "normal_max": 11.0, "default": 7.0},
    "hemoglobin": {"min": 5.0, "max": 20.0, "normal_min": 12.0, "normal_max": 17.5, "default": 14.5},
    "platelets": {"min": 10.0, "max": 1000.0, "normal_min": 150.0, "normal_max": 450.0, "default": 280.0},
    "creatinine": {"min": 0.1, "max": 15.0, "normal_min": 0.5, "normal_max": 1.2, "default": 0.9},
    "crp": {"min": 0.0, "max": 300.0, "normal_min": 0.0, "normal_max": 3.0, "default": 1.0}
}

# Machine Learning Schema Definitions
TARGET_COL = "admitted"

NUMERICAL_FEATURES = [
    "age", "bmi", "blood_pressure_systolic", "blood_pressure_diastolic",
    "heart_rate", "temperature", "oxygen_saturation", "respiratory_rate",
    "blood_sugar", "white_blood_cell_count", "hemoglobin", "platelets", 
    "creatinine", "crp"
]

CATEGORICAL_FEATURES = [
    "gender", "blood_type", "insurance_provider", 
    "smoking_status", "alcohol_consumption", "physical_activity",
    "appointment_priority", "doctor_specialty", "admission_type", "primary_symptom"
]

ENGINEERED_FEATURES = [
    "chronic_disease_count", "comorbidity_score", "vital_stability_score",
    "lifestyle_risk_score", "health_risk_score", "emergency_risk_indicator"
]

# Serialized Asset Paths
MODEL_PATH = MODELS_DIR / "best_model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
FEATURES_LIST_PATH = MODELS_DIR / "features_list.pkl"

# Model Selection Hyperparameters Configuration
HYPERPARAMETER_TUNING = True
CV_FOLDS = 5
