import random
import sqlite3
import math
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from config import (
    logger, DB_PATH, NUM_PATIENTS, NUM_DOCTORS, NUM_APPOINTMENTS, RANDOM_SEED, CLINICAL_BOUNDS
)
from database.schema import get_connection, create_database

def set_seeds(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)

# Clinical Constants for Generation
DEPARTMENTS = [
    {"name": "Cardiology", "head": "Dr. Sarah Jenkins", "specialty": "Cardiologist"},
    {"name": "Pulmonology", "head": "Dr. Robert Vance", "specialty": "Pulmonologist"},
    {"name": "Nephrology", "head": "Dr. Angela Martin", "specialty": "Nephrologist"},
    {"name": "Endocrinology", "head": "Dr. Samuel Oak", "specialty": "Endocrinologist"},
    {"name": "Gastroenterology", "head": "Dr. Gregory House", "specialty": "Gastroenterologist"},
    {"name": "General Medicine", "head": "Dr. John Watson", "specialty": "Internist"},
    {"name": "Neurology", "head": "Dr. Charles Xavier", "specialty": "Neurologist"},
    {"name": "Orthopedics", "head": "Dr. Stephen Strange", "specialty": "Orthopedic Surgeon"}
]

FIRST_NAMES = [
    "James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda", 
    "William", "Elizabeth", "David", "Barbara", "Richard", "Susan", "Joseph", "Jessica",
    "Thomas", "Sarah", "Charles", "Karen", "Christopher", "Nancy", "Daniel", "Lisa",
    "Matthew", "Betty", "Anthony", "Margaret", "Mark", "Sandra", "Donald", "Ashley",
    "Steven", "Kimberly", "Paul", "Emily", "Andrew", "Donna", "Joshua", "Michelle"
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
    "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas",
    "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson", "White",
    "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson", "Walker", "Young",
    "Allen", "King", "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores"
]

SYMPTOMS = [
    {"symptom": "Chest Pain", "risk": 1.5, "spec": "Cardiology"},
    {"symptom": "Shortness of Breath", "risk": 1.3, "spec": "Pulmonology"},
    {"symptom": "Severe Abdominal Pain", "risk": 1.0, "spec": "Gastroenterology"},
    {"symptom": "Confusion & Disorientation", "risk": 1.4, "spec": "Neurology"},
    {"symptom": "Fever & Chills", "risk": 0.6, "spec": "General Medicine"},
    {"symptom": "Joint Pain & Swelling", "risk": 0.3, "spec": "Orthopedics"},
    {"symptom": "Frequent Urination & Fatigue", "risk": 0.5, "spec": "Endocrinology"},
    {"symptom": "Nausea & Vomiting", "risk": 0.4, "spec": "Gastroenterology"},
    {"symptom": "Severe Headache", "risk": 0.6, "spec": "Neurology"},
    {"symptom": "Chronic Cough", "risk": 0.5, "spec": "Pulmonology"}
]

CHRONIC_CONDITIONS = [
    {"name": "Hypertension", "risk_weight": 0.4},
    {"name": "Type 2 Diabetes", "risk_weight": 0.5},
    {"name": "Asthma", "risk_weight": 0.3},
    {"name": "Chronic Kidney Disease", "risk_weight": 0.8},
    {"name": "Coronary Artery Disease", "risk_weight": 0.7},
    {"name": "COPD", "risk_weight": 0.6},
    {"name": "Hypothyroidism", "risk_weight": 0.1},
    {"name": "Osteoarthritis", "risk_weight": 0.2},
    {"name": "Congestive Heart Failure", "risk_weight": 0.9},
    {"name": "Depression", "risk_weight": 0.1}
]

MEDICATIONS = {
    "Hypertension": ["Lisinopril", "Amlodipine", "Metoprolol"],
    "Type 2 Diabetes": ["Metformin", "Glipizide", "Insulin Glargine"],
    "Asthma": ["Albuterol", "Fluticasone"],
    "Chronic Kidney Disease": ["Epoetin Alfa", "Furosemide"],
    "Coronary Artery Disease": ["Atorvastatin", "Aspirin", "Clopidogrel"],
    "COPD": ["Tiotropium", "Budensonide"],
    "Hypothyroidism": ["Levothyroxine"],
    "Osteoarthritis": ["Meloxicam", "Acetaminophen"],
    "Congestive Heart Failure": ["Carvedilol", "Spironolactone", "Entresto"],
    "Depression": ["Sertraline", "Escitalopram"]
}

def generate_departments(conn: sqlite3.Connection) -> None:
    """Insert static departments."""
    cursor = conn.cursor()
    for dept in DEPARTMENTS:
        cursor.execute(
            "INSERT INTO departments (name, head_physician) VALUES (?, ?);",
            (dept["name"], dept["head"])
        )
    conn.commit()

def generate_doctors(conn: sqlite3.Connection) -> None:
    """Insert random doctors linked to departments."""
    cursor = conn.cursor()
    cursor.execute("SELECT department_id, name FROM departments;")
    depts = cursor.fetchall()
    
    # Map department name to ID
    dept_map = {name: dept_id for dept_id, name in depts}
    
    for i in range(NUM_DOCTORS):
        dept_info = random.choice(DEPARTMENTS)
        dept_id = dept_map[dept_info["name"]]
        doc_first = random.choice(FIRST_NAMES)
        doc_last = random.choice(LAST_NAMES)
        doc_name = f"Dr. {doc_first} {doc_last}"
        cursor.execute(
            "INSERT INTO doctors (name, specialty, department_id) VALUES (?, ?, ?);",
            (doc_name, dept_info["specialty"], dept_id)
        )
    conn.commit()

def generate_patients(conn: sqlite3.Connection) -> list:
    """Generate realistic patient records and return their generated details."""
    cursor = conn.cursor()
    patient_ids = []
    
    insurance_providers = ["Blue Cross", "Aetna", "UnitedHealth", "Cigna", "Humana", "Medicare", "Medicaid"]
    blood_types = ["O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"]
    smoking_options = ["Never smoked", "Former smoker", "Everyday smoker", "Occasional smoker"]
    alcohol_options = ["Non-drinker", "Social drinker", "Heavy drinker"]
    activity_options = ["Sedentary", "Lightly active", "Moderately active", "Very active"]
    
    start_date = datetime.now() - timedelta(days=365 * 2) # 2 years back
    
    patients_data = []
    
    for i in range(NUM_PATIENTS):
        first = random.choice(FIRST_NAMES)
        last = random.choice(LAST_NAMES)
        # Age distribution: skew slightly older for realistic clinical data
        age = int(np.clip(np.random.normal(55, 18), 18, 95))
        gender = random.choice(["Male", "Female", "Other"])
        blood = random.choice(blood_types)
        ins = random.choice(insurance_providers)
        
        # Correlate smoking/alcohol slightly with age & demographic
        smoking = random.choice(smoking_options)
        alcohol = random.choice(alcohol_options)
        activity = random.choice(activity_options)
        
        # Registration date
        reg_days = random.randint(0, 365 * 2)
        reg_date = (start_date + timedelta(days=reg_days)).strftime("%Y-%m-%d")
        
        cursor.execute("""
            INSERT INTO patients (
                first_name, last_name, age, gender, blood_type, insurance_provider,
                smoking_status, alcohol_consumption, physical_activity, registration_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, (first, last, age, gender, blood, ins, smoking, alcohol, activity, reg_date))
        
        patient_id = cursor.lastrowid
        patient_ids.append(patient_id)
        patients_data.append({
            "patient_id": patient_id,
            "age": age,
            "gender": gender,
            "smoking_status": smoking,
            "alcohol_consumption": alcohol,
            "physical_activity": activity
        })
        
    conn.commit()
    return patients_data

def generate_medical_history_and_meds(conn: sqlite3.Connection, patients: list) -> dict:
    """Generate medical history and active medications for patients."""
    cursor = conn.cursor()
    patient_history_map = {}
    
    for pat in patients:
        p_id = pat["patient_id"]
        age = pat["age"]
        
        # Older patients have higher probability of chronic diseases
        num_conditions = 0
        if age > 75:
            num_conditions = random.randint(1, 4)
        elif age > 60:
            num_conditions = random.randint(0, 3)
        elif age > 40:
            num_conditions = random.randint(0, 2)
        else:
            num_conditions = 1 if random.random() < 0.15 else 0
            
        selected_conditions = random.sample(CHRONIC_CONDITIONS, min(num_conditions, len(CHRONIC_CONDITIONS)))
        patient_history_map[p_id] = selected_conditions
        
        for cond in selected_conditions:
            diag_years_back = random.randint(1, min(15, max(1, age - 18)))
            diag_date = (datetime.now() - timedelta(days=diag_years_back * 365)).strftime("%Y-%m-%d")
            severity = random.choice(["Mild", "Moderate", "Severe"])
            
            cursor.execute("""
                INSERT INTO medical_history (patient_id, condition_name, diagnosis_date, severity, is_chronic)
                VALUES (?, ?, ?, ?, ?);
            """, (p_id, cond["name"], diag_date, severity, 1))
            
            # Active medications
            if cond["name"] in MEDICATIONS:
                drugs = MEDICATIONS[cond["name"]]
                drug_name = random.choice(drugs)
                dosage = random.choice(["5mg", "10mg", "20mg", "50mg", "100mg"])
                freq = random.choice(["Once daily", "Twice daily", "As needed"])
                start_med = diag_date
                
                cursor.execute("""
                    INSERT INTO medications (patient_id, drug_name, dosage, frequency, start_date)
                    VALUES (?, ?, ?, ?, ?);
                """, (p_id, drug_name, dosage, freq, start_med))
                
    conn.commit()
    return patient_history_map

def generate_clinical_records(conn: sqlite3.Connection, patients: list, history_map: dict) -> None:
    """Generate appointments, vitals, lab reports, and admissions based on clinical rules."""
    cursor = conn.cursor()
    
    # Query doctors
    cursor.execute("SELECT doctor_id, specialty, department_id FROM doctors;")
    doctors = cursor.fetchall()
    
    start_date = datetime.now() - timedelta(days=365 * 1.5)
    
    for i in range(NUM_APPOINTMENTS):
        patient = random.choice(patients)
        p_id = patient["patient_id"]
        age = patient["age"]
        
        # Select symptom and priority
        symptom_info = random.choice(SYMPTOMS)
        symptom = symptom_info["symptom"]
        
        # Clinical Priority: Correlated with severity of symptom
        priority_roll = random.random()
        if symptom in ["Chest Pain", "Shortness of Breath", "Confusion & Disorientation"]:
            priority = "Emergency" if priority_roll < 0.6 else ("Urgent" if priority_roll < 0.9 else "Routine")
        elif symptom in ["Severe Abdominal Pain", "Severe Headache"]:
            priority = "Emergency" if priority_roll < 0.2 else ("Urgent" if priority_roll < 0.7 else "Routine")
        else:
            priority = "Emergency" if priority_roll < 0.05 else ("Urgent" if priority_roll < 0.2 else "Routine")
            
        # Select Doctor matching specialty (or General Medicine if no match)
        target_spec = symptom_info["spec"]
        matching_docs = [doc for doc in doctors if doc[1] == target_spec or (doc[1] == "Internist" and target_spec == "General Medicine")]
        if not matching_docs:
            matching_docs = doctors
        doc_id, doc_spec, dept_id = random.choice(matching_docs)
        
        app_days = random.randint(0, int(365 * 1.5))
        app_date_dt = start_date + timedelta(days=app_days)
        app_date = app_date_dt.strftime("%Y-%m-%d")
        
        # Insert appointment
        cursor.execute("""
            INSERT INTO appointments (patient_id, doctor_id, appointment_date, appointment_priority, status, primary_symptom)
            VALUES (?, ?, ?, ?, 'Completed', ?);
        """, (p_id, doc_id, app_date, priority, symptom))
        
        appointment_id = cursor.lastrowid
        
        # Vitals generation with physiology-correlated ranges
        # High-risk symptoms alter vital signs
        systolic_base = 120
        diastolic_base = 80
        hr_base = 75
        temp_base = 36.8
        spo2_base = 98
        rr_base = 16
        bmi_base = float(np.clip(np.random.normal(27, 6), CLINICAL_BOUNDS["bmi"]["min"], CLINICAL_BOUNDS["bmi"]["max"]))
        
        # Patient chronic conditions alter baseline vitals
        p_history = history_map.get(p_id, [])
        h_names = [c["name"] for c in p_history]
        
        if "Hypertension" in h_names:
            systolic_base += random.randint(15, 35)
            diastolic_base += random.randint(8, 20)
        if "Congestive Heart Failure" in h_names:
            hr_base += random.randint(10, 25)
            spo2_base -= random.randint(1, 3)
        if "COPD" in h_names or "Asthma" in h_names:
            spo2_base -= random.randint(1, 4)
            rr_base += random.randint(2, 5)
            
        # Current Symptom alters vitals
        if symptom == "Chest Pain":
            systolic_base += random.randint(10, 30)
            hr_base += random.randint(15, 40)
        elif symptom == "Shortness of Breath":
            spo2_base -= random.randint(3, 8)
            rr_base += random.randint(5, 12)
            hr_base += random.randint(10, 25)
        elif symptom == "Fever & Chills":
            temp_base += random.uniform(1.2, 3.2)
            hr_base += random.randint(10, 25)
            rr_base += random.randint(2, 6)
        elif symptom == "Confusion & Disorientation":
            spo2_base -= random.randint(2, 6)
            systolic_base -= random.randint(10, 30) # potential shock
            
        # Introduce lifestyle factor correlations
        if patient["smoking_status"] == "Everyday smoker":
            spo2_base -= random.randint(1, 2)
            systolic_base += random.randint(3, 8)
        if patient["alcohol_consumption"] == "Heavy drinker":
            systolic_base += random.randint(4, 10)
            
        # Draw final vitals with random physiological noise
        bp_systolic = int(np.clip(np.random.normal(systolic_base, 8), CLINICAL_BOUNDS["blood_pressure_systolic"]["min"], CLINICAL_BOUNDS["blood_pressure_systolic"]["max"]))
        bp_diastolic = int(np.clip(np.random.normal(diastolic_base, 6), CLINICAL_BOUNDS["blood_pressure_diastolic"]["min"], CLINICAL_BOUNDS["blood_pressure_diastolic"]["max"]))
        hr = int(np.clip(np.random.normal(hr_base, 10), CLINICAL_BOUNDS["heart_rate"]["min"], CLINICAL_BOUNDS["heart_rate"]["max"]))
        temp = float(np.clip(np.random.normal(temp_base, 0.4), CLINICAL_BOUNDS["temperature"]["min"], CLINICAL_BOUNDS["temperature"]["max"]))
        spo2 = float(np.clip(np.random.normal(spo2_base, 1.5), CLINICAL_BOUNDS["oxygen_saturation"]["min"], CLINICAL_BOUNDS["oxygen_saturation"]["max"]))
        rr = int(np.clip(np.random.normal(rr_base, 2), CLINICAL_BOUNDS["respiratory_rate"]["min"], CLINICAL_BOUNDS["respiratory_rate"]["max"]))
        
        # Insert Vitals
        cursor.execute("""
            INSERT INTO vital_signs (
                patient_id, recording_time, blood_pressure_systolic, blood_pressure_diastolic,
                heart_rate, temperature, oxygen_saturation, respiratory_rate, bmi
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, (p_id, app_date + " 09:00:00", bp_systolic, bp_diastolic, hr, temp, spo2, rr, bmi_base))
        
        # Lab values generation with physiology-correlated ranges
        glu_base = 95
        crea_base = 0.9
        wbc_base = 7.0
        hb_base = 14.5
        plt_base = 280.0
        crp_base = 1.0
        
        if "Type 2 Diabetes" in h_names:
            glu_base += random.randint(40, 160)
        if "Chronic Kidney Disease" in h_names:
            crea_base += random.uniform(1.2, 4.5)
            hb_base -= random.uniform(1.5, 3.5) # Anemia of CKD
            
        if symptom == "Fever & Chills": # infection
            wbc_base += random.uniform(4.0, 12.0)
            crp_base += random.uniform(15.0, 90.0)
        elif symptom == "Confusion & Disorientation" and age > 75: # potential UTI/sepsis in elderly
            wbc_base += random.uniform(3.0, 9.0)
            crp_base += random.uniform(20.0, 100.0)
            
        glu = float(np.clip(np.random.normal(glu_base, 15), CLINICAL_BOUNDS["blood_sugar"]["min"], CLINICAL_BOUNDS["blood_sugar"]["max"]))
        crea = float(np.clip(np.random.normal(crea_base, 0.2), CLINICAL_BOUNDS["creatinine"]["min"], CLINICAL_BOUNDS["creatinine"]["max"]))
        wbc = float(np.clip(np.random.normal(wbc_base, 2.0), CLINICAL_BOUNDS["white_blood_cell_count"]["min"], CLINICAL_BOUNDS["white_blood_cell_count"]["max"]))
        hb = float(np.clip(np.random.normal(hb_base, 1.2), CLINICAL_BOUNDS["hemoglobin"]["min"], CLINICAL_BOUNDS["hemoglobin"]["max"]))
        plt = float(np.clip(np.random.normal(plt_base, 45.0), CLINICAL_BOUNDS["platelets"]["min"], CLINICAL_BOUNDS["platelets"]["max"]))
        crp = float(np.clip(np.random.normal(crp_base, 5.0), CLINICAL_BOUNDS["crp"]["min"], CLINICAL_BOUNDS["crp"]["max"]))
        
        # Insert Lab Reports
        cursor.execute("""
            INSERT INTO lab_reports (
                patient_id, appointment_id, test_date, blood_sugar, creatinine,
                white_blood_cell_count, hemoglobin, platelets, crp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, (p_id, appointment_id, app_date, glu, crea, wbc, hb, plt, crp))
        
        # RISK MODEL & ADMISSION ASSIGNMENT
        # Construct logit based on clinical risk factors
        logit = -3.8  # Base rate intercept (leads to ~15-20% baseline admission rate)
        
        # Age risk
        if age > 75:
            logit += 1.4
        elif age > 60:
            logit += 0.7
        elif age < 5:
            logit += 0.8  # infants
            
        # BMI risk
        if bmi_base > 35:
            logit += 0.8
        elif bmi_base > 30:
            logit += 0.4
            
        # Vitals stability risk
        if bp_systolic > 180 or bp_systolic < 80:
            logit += 1.8
        elif bp_systolic > 150 or bp_systolic < 90:
            logit += 0.8
            
        if hr > 120 or hr < 45:
            logit += 1.5
        elif hr > 100 or hr < 55:
            logit += 0.6
            
        if temp > 39.0 or temp < 35.0:
            logit += 2.0
        elif temp > 38.0 or temp < 36.0:
            logit += 0.8
            
        if spo2 < 88:
            logit += 4.5  # extreme respiratory distress (almost always admit)
        elif spo2 < 92:
            logit += 2.8
        elif spo2 < 95:
            logit += 1.2
            
        if rr > 28:
            logit += 2.5
        elif rr > 22:
            logit += 1.2
            
        # Labs risk
        if wbc > 15.0 or wbc < 3.0:
            logit += 1.6
        if crea > 2.0:
            logit += 2.2
        elif crea > 1.4:
            logit += 0.9
        if crp > 50.0:
            logit += 1.8
        elif crp > 15.0:
            logit += 0.7
        if hb < 9.0:
            logit += 1.5
            
        # Chronic conditions comorbidity risk
        num_chronic = len(p_history)
        if num_chronic >= 3:
            logit += 1.6
        elif num_chronic >= 1:
            logit += 0.6
            
        # Add weights from specific severe conditions
        for cond in p_history:
            logit += cond["weight_weight"] if "weight_weight" in cond else cond["risk_weight"]
            
        # Symptom specific risk weights
        logit += symptom_info["risk"]
        
        # Priority risk
        if priority == "Emergency":
            logit += 2.2
        elif priority == "Urgent":
            logit += 1.0
            
        # Convert to probability and draw admission status
        prob = 1.0 / (1.0 + math.exp(-logit))
        admitted = 1 if random.random() < prob else 0
        
        # Generate admission record if admitted = 1 (and 15% of non-admitted to record outpatient discharges)
        # Note: In standard hospital data, both outpatient discharges (admitted=0) and inpatient admissions (admitted=1) are recorded.
        # Let's write them.
        if admitted == 1 or random.random() < 0.15:
            admission_type = "Emergency" if priority == "Emergency" else ("Urgent" if priority == "Urgent" else "Elective")
            
            # Map symptom to a primary diagnosis
            diagnosis_map = {
                "Chest Pain": "Acute Coronary Syndrome",
                "Shortness of Breath": "COPD Exacerbation / Pneumonia",
                "Severe Abdominal Pain": "Acute Appendicitis / Gastroenteritis",
                "Confusion & Disorientation": "Encephalopathy / Stroke",
                "Fever & Chills": "Sepsis / Urinary Tract Infection",
                "Joint Pain & Swelling": "Septic Arthritis",
                "Frequent Urination & Fatigue": "Diabetic Ketoacidosis",
                "Nausea & Vomiting": "Dehydration / Gastritis",
                "Severe Headache": "Migraine / Intracranial Hemorrhage",
                "Chronic Cough": "Bronchitis"
            }
            primary_diag = diagnosis_map.get(symptom, "Unspecified Medical Evaluation")
            
            # Cost and length of stay depend heavily on admitted status and severity
            if admitted == 1:
                los = int(np.clip(np.random.geometric(p=0.25) + 1, 2, 21))
                cost = los * float(np.random.normal(1800, 300)) + float(np.random.normal(5000, 1000))
                # clamp cost to positive
                cost = max(1000.0, cost)
            else:
                los = 0
                cost = float(np.random.normal(250, 50))
                cost = max(50.0, cost)
                
            discharge_date = (app_date_dt + timedelta(days=los)).strftime("%Y-%m-%d") if admitted == 1 else app_date
            
            cursor.execute("""
                INSERT INTO admissions (
                    patient_id, admission_date, discharge_date, admission_type, primary_diagnosis, cost, length_of_stay, admitted
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """, (p_id, app_date, discharge_date, admission_type, primary_diag, cost, los, admitted))
            
    conn.commit()

def generate_all_data(db_path: Path = DB_PATH) -> None:
    """Trigger the complete relational database creation and synthetic generation process."""
    logger.info("Starting relational database generation pipeline...")
    set_seeds()
    create_database(db_path, drop_tables=True)
    
    conn = get_connection(db_path)
    try:
        generate_departments(conn)
        generate_doctors(conn)
        patients = generate_patients(conn)
        history_map = generate_medical_history_and_meds(conn, patients)
        generate_clinical_records(conn, patients, history_map)
        logger.info("Database generation finished successfully.")
    except Exception as e:
        logger.error(f"Error during database generation: {str(e)}", exc_info=True)
        raise e
    finally:
        conn.close()

if __name__ == "__main__":
    generate_all_data()
