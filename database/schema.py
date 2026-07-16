import sqlite3
from pathlib import Path
from config import logger, DB_PATH

def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Establish a connection to the SQLite database with foreign key support enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def create_database(db_path: Path = DB_PATH, drop_tables: bool = False) -> None:
    """Create normalized relational database tables for the hospital data."""
    logger.info(f"Initializing database at {db_path} (drop_tables={drop_tables})")
    conn = get_connection(db_path)
    cursor = conn.cursor()

    if drop_tables:
        tables = [
            "medications", "vital_signs", "lab_reports", "medical_history",
            "admissions", "appointments", "doctors", "departments", "patients"
        ]
        for table in tables:
            cursor.execute(f"DROP TABLE IF EXISTS {table};")
        logger.info("Dropped existing tables for database reset.")

    # 1. Departments Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS departments (
        department_id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE,
        head_physician TEXT NOT NULL
    );
    """)

    # 2. Doctors Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS doctors (
        doctor_id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        specialty TEXT NOT NULL,
        department_id INTEGER NOT NULL,
        FOREIGN KEY (department_id) REFERENCES departments(department_id) ON DELETE CASCADE
    );
    """)

    # 3. Patients Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS patients (
        patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
        first_name TEXT NOT NULL,
        last_name TEXT NOT NULL,
        age INTEGER NOT NULL,
        gender TEXT NOT NULL,
        blood_type TEXT NOT NULL,
        insurance_provider TEXT NOT NULL,
        smoking_status TEXT NOT NULL,
        alcohol_consumption TEXT NOT NULL,
        physical_activity TEXT NOT NULL,
        registration_date TEXT NOT NULL
    );
    """)

    # 4. Appointments Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS appointments (
        appointment_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER NOT NULL,
        doctor_id INTEGER NOT NULL,
        appointment_date TEXT NOT NULL,
        appointment_priority TEXT NOT NULL,
        status TEXT NOT NULL,
        primary_symptom TEXT NOT NULL,
        FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
        FOREIGN KEY (doctor_id) REFERENCES doctors(doctor_id) ON DELETE CASCADE
    );
    """)

    # 5. Admissions Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS admissions (
        admission_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER NOT NULL,
        admission_date TEXT NOT NULL,
        discharge_date TEXT,
        admission_type TEXT NOT NULL,
        primary_diagnosis TEXT NOT NULL,
        cost REAL NOT NULL,
        length_of_stay INTEGER,
        admitted INTEGER NOT NULL DEFAULT 0, -- Target variable (0 or 1)
        FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
    );
    """)

    # 6. Medical History Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS medical_history (
        history_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER NOT NULL,
        condition_name TEXT NOT NULL,
        diagnosis_date TEXT NOT NULL,
        severity TEXT NOT NULL,
        is_chronic INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
    );
    """)

    # 7. Laboratory Reports Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS lab_reports (
        report_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER NOT NULL,
        appointment_id INTEGER NOT NULL,
        test_date TEXT NOT NULL,
        blood_sugar REAL NOT NULL,
        creatinine REAL NOT NULL,
        white_blood_cell_count REAL NOT NULL,
        hemoglobin REAL NOT NULL,
        platelets REAL NOT NULL,
        crp REAL NOT NULL,
        FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
        FOREIGN KEY (appointment_id) REFERENCES appointments(appointment_id) ON DELETE CASCADE
    );
    """)

    # 8. Vital Signs Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS vital_signs (
        vital_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER NOT NULL,
        recording_time TEXT NOT NULL,
        blood_pressure_systolic INTEGER NOT NULL,
        blood_pressure_diastolic INTEGER NOT NULL,
        heart_rate INTEGER NOT NULL,
        temperature REAL NOT NULL,
        oxygen_saturation REAL NOT NULL,
        respiratory_rate INTEGER NOT NULL,
        bmi REAL NOT NULL,
        FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
    );
    """)

    # 9. Medications Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS medications (
        medication_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id INTEGER NOT NULL,
        drug_name TEXT NOT NULL,
        dosage TEXT NOT NULL,
        frequency TEXT NOT NULL,
        start_date TEXT NOT NULL,
        end_date TEXT,
        FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
    );
    """)

    # Add indices for fast joins and queries
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_patients_age ON patients(age);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_appointments_patient ON appointments(patient_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_admissions_patient ON admissions(patient_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_vitals_patient ON vital_signs(patient_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_labs_patient ON lab_reports(patient_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_history_patient ON medical_history(patient_id);")

    conn.commit()
    conn.close()
    logger.info("Database schema and indexes created successfully.")

if __name__ == "__main__":
    create_database(drop_tables=True)
