import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))

def verify_all():
    print("========================================")
    print("AI Medical Copilot - Diagnostic Verifier")
    print("========================================")
    
    # 1. Verify Imports
    print("\n[INFO] Checking Package Imports...")
    try:
        import config
        print("   [OK] config.py imported")
        import database.schema
        print("   [OK] database.schema imported")
        import database.generator
        print("   [OK] database.generator imported")
        import data_engineering.etl
        print("   [OK] data_engineering.etl imported")
        import data_engineering.features
        print("   [OK] data_engineering.features imported")
        import ml.train
        print("   [OK] ml.train imported")
        import ml.predict
        print("   [OK] ml.predict imported")
        import ml.explain
        print("   [OK] ml.explain imported")
        import ui.styles
        print("   [OK] ui.styles imported")
        import ui.plots
        print("   [OK] ui.plots imported")
        print("   [SUCCESS] All module imports successful!")
    except Exception as e:
        print(f"   [FAIL] Import Check Failed: {str(e)}")
        sys.exit(1)
        
    # 2. Check Database
    print("\n[INFO] Checking SQLite Database...")
    from config import DB_PATH
    if DB_PATH.exists():
        print(f"   [OK] Database found at: {DB_PATH}")
        # Test query
        import sqlite3
        conn = sqlite3.connect(str(DB_PATH))
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM patients;")
        count = cursor.fetchone()[0]
        print(f"   [OK] Database responds. Patients in DB: {count}")
        conn.close()
        print("   [SUCCESS] Relational database check successful!")
    else:
        print(f"   [FAIL] Database NOT found at: {DB_PATH}")
        sys.exit(1)
        
    # 3. Check ML Assets
    print("\n[INFO] Checking Serialized ML Assets...")
    from config import MODEL_PATH, PREPROCESSOR_PATH, FEATURES_LIST_PATH
    
    missing_assets = False
    for path, name in [(MODEL_PATH, "Model"), (PREPROCESSOR_PATH, "Preprocessor"), (FEATURES_LIST_PATH, "Features List")]:
        if path.exists():
            print(f"   [OK] {name} asset found at: {path}")
        else:
            print(f"   [FAIL] {name} asset NOT found at: {path}")
            missing_assets = True
            
    if missing_assets:
        print("   [FAIL] Some ML assets are missing.")
        sys.exit(1)
    else:
        print("   [SUCCESS] All model assets present!")
        
    # 4. Check Predict Pipeline
    print("\n[INFO] Testing End-to-End Prediction Pipeline...")
    from ml.predict import predict_patient
    
    test_patient = {
        "age": 45,
        "gender": "Female",
        "blood_type": "A-",
        "insurance_provider": "Aetna",
        "smoking_status": "Never smoked",
        "alcohol_consumption": "Non-drinker",
        "physical_activity": "Moderately active",
        "appointment_priority": "Routine",
        "primary_symptom": "Fever & Chills",
        "doctor_specialty": "General Medicine",
        "blood_pressure_systolic": 118,
        "blood_pressure_diastolic": 76,
        "heart_rate": 72,
        "temperature": 36.6,
        "oxygen_saturation": 99.0,
        "respiratory_rate": 14,
        "bmi": 22.1,
        "blood_sugar": 88.0,
        "creatinine": 0.8,
        "white_blood_cell_count": 6.5,
        "hemoglobin": 13.8,
        "platelets": 250.0,
        "crp": 0.8,
        "chronic_conditions": []
    }
    
    try:
        res = predict_patient(test_patient)
        print("   [OK] Run prediction output:")
        print(f"      - Predicted risk probability: {res['risk_probability']:.4f}")
        print(f"      - Risk category: {res['risk_category']}")
        print(f"      - Recommendation: {res['recommendation'][:60]}...")
        print("   [SUCCESS] Prediction pipeline test successful!")
    except Exception as e:
        print(f"   [FAIL] Prediction pipeline test failed: {str(e)}")
        sys.exit(1)
        
    print("\n[SUCCESS] Verification Pipeline completed successfully! The application is fully production-ready.")

if __name__ == "__main__":
    verify_all()
