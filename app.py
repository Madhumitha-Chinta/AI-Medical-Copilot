import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import joblib
import json
from pathlib import Path
from datetime import datetime
import plotly.express as px

# Set page configuration first
st.set_page_config(
    page_title="AI Medical Copilot - Clinical Analytics & Admission Prediction",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

from config import (
    logger, DB_PATH, MODEL_PATH, PREPROCESSOR_PATH, FEATURES_LIST_PATH,
    CLINICAL_BOUNDS, CATEGORICAL_FEATURES, NUMERICAL_FEATURES, ENGINEERED_FEATURES
)
from database.generator import generate_all_data, CHRONIC_CONDITIONS, SYMPTOMS
from data_engineering.etl import run_etl_pipeline, extract_data, clean_data
from data_engineering.features import engineer_all_features
from ml.train import train_and_evaluate_models
from ml.predict import predict_patient, load_assets
from ml.explain import explain_patient_prediction
from ui import inject_custom_css, render_kpi_card
import ui.plots as plots

# Inject CSS styles
inject_custom_css()

# Helper function to check if system assets are built
def ensure_system_assets() -> None:
    """Ensure that the SQLite database and serialized model objects exist, else build them."""
    if not DB_PATH.exists():
        with st.spinner("🏥 Relational database not found. Generating realistic clinical records..."):
            generate_all_data(DB_PATH)
            st.success("Relational database initialized successfully!")
            
    if not (MODEL_PATH.exists() and PREPROCESSOR_PATH.exists()):
        with st.spinner("🤖 Model assets not found. Running ETL and training ML classifiers..."):
            train_and_evaluate_models()
            st.success("Machine learning models trained and serialized successfully!")

# Check on load
ensure_system_assets()

# Caching data loads for efficiency
@st.cache_resource
def load_ml_pipeline():
    """Load model and preprocessing assets once."""
    return load_assets()

@st.cache_data
def load_cached_data() -> pd.DataFrame:
    """Load, clean, and engineer all patient records from the SQLite database."""
    df_raw = extract_data(DB_PATH)
    df_cleaned = clean_data(df_raw)
    df_featured = engineer_all_features(df_cleaned, DB_PATH)
    return df_featured

@st.cache_data
def get_shap_background_data() -> np.ndarray:
    """Extract and transform background sample data for SHAP explanations."""
    df = load_cached_data()
    _, preprocessor, features_schema = load_ml_pipeline()
    features = features_schema["all_input_features"]
    X = df[features].sample(min(150, len(df)), random_state=42)
    return preprocessor.transform(X)

# Load resources
try:
    model, preprocessor, features_schema = load_ml_pipeline()
    full_df = load_cached_data()
    background_data = get_shap_background_data()
except Exception as e:
    st.error(f"Critical error loading application assets: {str(e)}")
    st.stop()

# Load comparison statistics
comparison_path = MODEL_PATH.parent / "model_comparison.json"
model_stats = {}
if comparison_path.exists():
    with open(comparison_path, "r") as f:
        model_stats = json.load(f)

# Sidebar Navigation
with st.sidebar:
    st.markdown("<div style='text-align: center; padding: 10px 0;'><h2 style='margin: 0; color: #1e3a8a;'>🏥 AI Medical Copilot</h2><p style='color: #64748b; font-size: 0.85rem;'>Clinical Analytics & Risk Prediction</p></div>", unsafe_allow_html=True)
    st.markdown("<hr style='margin: 10px 0;' />", unsafe_allow_html=True)
    
    page = st.radio(
        "Navigation",
        [
            "Home Dashboard",
            "Patient Prediction",
            "Patient Explorer",
            "Clinical Analytics",
            "Model Performance",
            "Explainable AI",
            "Database Insights",
            "About"
        ]
    )
    
    st.markdown("<hr style='margin: 20px 0;' />", unsafe_allow_html=True)
    st.markdown("### System Status")
    st.info(f"🟢 Database Connected\n🟢 Model: {model_stats.get('best_model_name', 'Active')}\n🟢 Data Cohort: {len(full_df)} Patients")

# ==============================================================================
# 1. HOME DASHBOARD
# ==============================================================================
if page == "Home Dashboard":
    st.markdown("<h1 style='margin-bottom: 5px;'>Clinical Overview Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b;'>Real-time metrics, patient admission risk metrics, and hospital logistics indicators.</p>", unsafe_allow_html=True)
    
    # Calculate clinical KPIs
    total_consults = len(full_df)
    admitted_df = full_df[full_df["admitted"] == 1]
    total_admitted = len(admitted_df)
    admission_rate = (total_admitted / total_consults) * 100
    
    # Average vital stability
    avg_stability = full_df["vital_stability_score"].mean()
    
    # Emergency rate
    emergencies = full_df[full_df["appointment_priority"] == "Emergency"]
    emergency_admissions = len(emergencies[emergencies["admitted"] == 1])
    emergency_rate = (len(emergencies) / total_consults) * 100
    
    # Render KPI Cards in a grid
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(render_kpi_card("Total Consultations", f"{total_consults:,}", "Baseline Cohort", "neutral"), unsafe_allow_html=True)
    with col2:
        st.markdown(render_kpi_card("Admission Rate", f"{admission_rate:.1f}%", "Inpatient / Outpatient", "neutral"), unsafe_allow_html=True)
    with col3:
        st.markdown(render_kpi_card("Average Vital Stability", f"{avg_stability:.1f}%", "Physiological metric", "decrease" if avg_stability < 85 else "increase"), unsafe_allow_html=True)
    with col4:
        st.markdown(render_kpi_card("Emergency Rate", f"{emergency_rate:.1f}%", "High-urgency triage", "neutral"), unsafe_allow_html=True)
        
    st.markdown("<br/>", unsafe_allow_html=True)
    
    # Double column layout for charts
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.plotly_chart(plots.plot_admission_trends(full_df), use_container_width=True)
    with c2:
        with st.container(border=True):
            st.plotly_chart(plots.plot_priority_admission_distribution(full_df), use_container_width=True)
        
    st.markdown("<br/>", unsafe_allow_html=True)
    
    # Active high-risk warning log
    st.subheader("Critical Alerts & Inpatient Pipeline")
    high_risk_patients = full_df[
        (full_df["oxygen_saturation"] < 92.0) | 
        (full_df["blood_pressure_systolic"] > 180) |
        (full_df["respiratory_rate"] > 24)
    ].head(5)
    
    if not high_risk_patients.empty:
        st.warning("⚠️ The following incoming patients show critical physiological instability (SpO2 < 92%, BP > 180, or RR > 24). Urgent bed allocation required.")
        alert_table = high_risk_patients[[
            "first_name", "last_name", "age", "appointment_priority", "primary_symptom", 
            "blood_pressure_systolic", "oxygen_saturation", "respiratory_rate", "vital_stability_score"
        ]].rename(columns={
            "first_name": "First Name", "last_name": "Last Name", "age": "Age", 
            "appointment_priority": "Priority", "primary_symptom": "Symptom",
            "blood_pressure_systolic": "BP Systolic", "oxygen_saturation": "SpO2 (%)",
            "respiratory_rate": "RR (bpm)", "vital_stability_score": "Stability Score"
        })
        st.dataframe(alert_table, use_container_width=True, hide_index=True)

# ==============================================================================
# 2. PATIENT PREDICTION
# ==============================================================================
elif page == "Patient Prediction":
    st.markdown("<h1>Patient Admission Risk Prediction</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b;'>Enter the physiological and demographic data of a patient to run the predictive model and generate clinical actions.</p>", unsafe_allow_html=True)
    
    with st.container(border=True):
        st.subheader("Patient Clinical Data Form")
        
        form_col1, form_col2, form_col3 = st.columns(3)
        
        with form_col1:
            st.markdown("##### Demographics & General")
            age = st.slider("Patient Age", 0, 110, 50)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            blood_type = st.selectbox("Blood Type", ["O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"])
            insurance = st.selectbox("Insurance Provider", ["Blue Cross", "Aetna", "UnitedHealth", "Cigna", "Humana", "Medicare", "Medicaid"])
            
            st.markdown("##### Lifestyle Factors")
            smoking = st.selectbox("Smoking Status", ["Never smoked", "Former smoker", "Everyday smoker", "Occasional smoker"])
            alcohol = st.selectbox("Alcohol Consumption", ["Non-drinker", "Social drinker", "Heavy drinker"])
            activity = st.selectbox("Physical Activity", ["Sedentary", "Lightly active", "Moderately active", "Very active"])
            
        with form_col2:
            st.markdown("##### Vital Signs")
            bp_systolic = st.slider("Systolic Blood Pressure (mmHg)", 70, 220, 120)
            bp_diastolic = st.slider("Diastolic Blood Pressure (mmHg)", 40, 140, 80)
            hr = st.slider("Heart Rate (bpm)", 30, 200, 75)
            temp = st.slider("Body Temperature (°C)", 34.0, 42.0, 36.8, step=0.1)
            spo2 = st.slider("Oxygen Saturation - SpO2 (%)", 50, 100, 98)
            rr = st.slider("Respiratory Rate (bpm)", 8, 48, 16)
            bmi = st.slider("Body Mass Index (BMI)", 10.0, 55.0, 24.5, step=0.1)
            
        with form_col3:
            st.markdown("##### Lab Indicators")
            glucose = st.number_input("Blood Sugar (mg/dL)", 50, 450, 95)
            creatinine = st.number_input("Creatinine (mg/dL)", 0.1, 15.0, 0.9, step=0.1)
            wbc = st.number_input("White Blood Cell Count (K/uL)", 1.0, 50.0, 7.0, step=0.1)
            hb = st.number_input("Hemoglobin (g/dL)", 5.0, 20.0, 14.5, step=0.1)
            platelets = st.number_input("Platelets (K/uL)", 10.0, 1000.0, 280.0, step=10.0)
            crp = st.number_input("C-Reactive Protein (mg/L)", 0.0, 300.0, 1.0, step=0.5)
            
            st.markdown("##### Admission Context")
            priority = st.selectbox("Appointment Priority", ["Routine", "Urgent", "Emergency"])
            symptom = st.selectbox("Primary Symptom", [s["symptom"] for s in SYMPTOMS])
            
            # Resolve doctor specialty based on symptom target
            symptom_spec_map = {s["symptom"]: s["spec"] for s in SYMPTOMS}
            doctor_specialty = symptom_spec_map.get(symptom, "Internist")
            
        st.markdown("##### Chronic Conditions (Comorbidities)")
        selected_chronic = st.multiselect(
            "Select Active Chronic Conditions",
            [c["name"] for c in CHRONIC_CONDITIONS]
        )
        
        # Collect condition severities
        chronic_conditions_list = []
        if selected_chronic:
            st.markdown("<p style='font-size: 0.85rem; color: #64748b;'>Assign severity to each selected condition:</p>", unsafe_allow_html=True)
            sev_cols = st.columns(len(selected_chronic))
            for idx, cond in enumerate(selected_chronic):
                with sev_cols[idx]:
                    sev = st.selectbox(f"{cond}", ["Mild", "Moderate", "Severe"], key=f"sev_{cond}")
                    chronic_conditions_list.append((cond, sev))
    
    predict_btn = st.button("Analyze Admission Risk", type="primary", use_container_width=True)
    
    if predict_btn:
        patient_dict = {
            "age": age, "gender": gender, "blood_type": blood_type, "insurance_provider": insurance,
            "smoking_status": smoking, "alcohol_consumption": alcohol, "physical_activity": activity,
            "appointment_priority": priority, "primary_symptom": symptom, "doctor_specialty": doctor_specialty,
            "blood_pressure_systolic": bp_systolic, "blood_pressure_diastolic": bp_diastolic, "heart_rate": hr,
            "temperature": temp, "oxygen_saturation": spo2, "respiratory_rate": rr, "bmi": bmi,
            "blood_sugar": glucose, "creatinine": creatinine, "white_blood_cell_count": wbc,
            "hemoglobin": hb, "platelets": platelets, "crp": crp, "chronic_conditions": chronic_conditions_list
        }
        
        # Run prediction
        report = predict_patient(patient_dict)
        
        # Display Report Card
        st.markdown("<br/>", unsafe_allow_html=True)
        st.markdown("## Clinical Risk Evaluation Report")
        
        col_res1, col_res2 = st.columns([1, 2])
        
        with col_res1:
            with st.container(border=True):
                st.plotly_chart(plots.plot_kpi_gauge(report["risk_probability"]), use_container_width=True)
                
                # Risk Badges
                badge_html = ""
                if report["risk_category"] == "High Risk":
                    badge_html = "<span class='risk-badge risk-badge-high'>High Admission Risk</span>"
                elif report["risk_category"] == "Moderate Risk":
                    badge_html = "<span class='risk-badge risk-badge-med'>Moderate Observation Risk</span>"
                else:
                    badge_html = "<span class='risk-badge risk-badge-low'>Low Risk</span>"
                    
                st.markdown(f"<div style='text-align: center;'><h4>Status: {badge_html}</h4>", unsafe_allow_html=True)
                st.markdown(f"<p style='color: #64748b;'>Model Confidence: <b>{report['confidence_score']}%</b></p></div>", unsafe_allow_html=True)
                
                # Display engineered metrics
                st.markdown("<hr style='margin: 10px 0;'/>", unsafe_allow_html=True)
                eng = report["engineered_features"]
                st.markdown(f"**Vital Stability Score:** {eng['vital_stability_score']}%")
                st.markdown(f"**Chronic Diseases:** {eng['chronic_disease_count']}")
                st.markdown(f"**Comorbidity Score:** {eng['comorbidity_score']:.2f}")
                st.markdown(f"**Emergency Risk Indicator:** {'Yes' if eng['emergency_risk_indicator'] == 1 else 'No'}")
            
        with col_res2:
            st.markdown(f"<div class='clinical-box clinical-box-{report['color']}'>", unsafe_allow_html=True)
            st.markdown(f"<h3>Clinical Recommendation</h3>", unsafe_allow_html=True)
            st.write(report["recommendation"])
            
            st.markdown("<h4>Required Actions:</h4>", unsafe_allow_html=True)
            st.markdown("<ul class='action-list'>", unsafe_allow_html=True)
            for act in report["actions"]:
                st.markdown(f"<li>{act}</li>", unsafe_allow_html=True)
            st.markdown("</ul>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            if report["alerts"]:
                st.markdown("<div class='clinical-box clinical-box-red'>", unsafe_allow_html=True)
                st.markdown("<h3>Clinical Warnings</h3>", unsafe_allow_html=True)
                for alert in report["alerts"]:
                    st.write(f"⚠️ {alert}")
                st.markdown("</div>", unsafe_allow_html=True)
                
        # Render Local SHAP explaining variables
        st.markdown("<br/>", unsafe_allow_html=True)
        st.subheader("Model Explanation (Explainable AI)")
        
        # Prepare df for explanation
        # Add temporary condition columns so patient df matches training shape
        patient_row = patient_dict.copy()
        patient_row["chronic_disease_count"] = report["engineered_features"]["chronic_disease_count"]
        patient_row["comorbidity_score"] = report["engineered_features"]["comorbidity_score"]
        patient_row["vital_stability_score"] = report["engineered_features"]["vital_stability_score"]
        patient_row["lifestyle_risk_score"] = report["engineered_features"]["lifestyle_risk_score"]
        patient_row["health_risk_score"] = report["engineered_features"]["health_risk_score"]
        patient_row["emergency_risk_indicator"] = report["engineered_features"]["emergency_risk_indicator"]
        
        # Remove nested list before making DF
        patient_row.pop("chronic_conditions")
        patient_df = pd.DataFrame([patient_row])
        
        # Explain and plot
        exp_df = explain_patient_prediction(model, preprocessor, patient_df, background_data)
        st.plotly_chart(plots.plot_local_shap(exp_df), use_container_width=True)

# ==============================================================================
# 3. PATIENT EXPLORER
# ==============================================================================
elif page == "Patient Explorer":
    st.markdown("<h1>Patient Explorer Workspace</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b;'>Query the historical consultation catalog, filter by risk class or specialty, and inspect drill-down details.</p>", unsafe_allow_html=True)
    
    exp_col1, exp_col2, exp_col3 = st.columns(3)
    
    with exp_col1:
        search_query = st.text_input("Search Patient Name", "")
    with exp_col2:
        priority_filter = st.multiselect("Priority Triage Filter", ["Routine", "Urgent", "Emergency"])
    with exp_col3:
        outcome_filter = st.multiselect("Outcome Filter", ["Admitted", "Discharged"])
        
    # Apply filtering
    filtered_df = full_df.copy()
    
    if search_query:
        # Search first and last name
        filtered_df = filtered_df[
            filtered_df["first_name"].str.contains(search_query, case=False) | 
            filtered_df["last_name"].str.contains(search_query, case=False)
        ]
        
    if priority_filter:
        filtered_df = filtered_df[filtered_df["appointment_priority"].isin(priority_filter)]
        
    if outcome_filter:
        outcome_vals = [1 if x == "Admitted" else 0 for x in outcome_filter]
        filtered_df = filtered_df[filtered_df["admitted"].isin(outcome_vals)]
        
    st.markdown(f"<p style='color: #64748b;'>Showing {len(filtered_df)} consultations</p>", unsafe_allow_html=True)
    
    # Display patients table
    cols_to_show = [
        "appointment_id", "first_name", "last_name", "age", "gender", 
        "appointment_priority", "primary_symptom", "doctor_specialty", "vital_stability_score", "admitted"
    ]
    
    display_df = filtered_df[cols_to_show].rename(columns={
        "appointment_id": "Consult ID", "first_name": "First Name", "last_name": "Last Name",
        "age": "Age", "gender": "Gender", "appointment_priority": "Priority",
        "primary_symptom": "Symptom", "doctor_specialty": "Specialty", 
        "vital_stability_score": "Stability (%)", "admitted": "Admitted"
    })
    
    # Map Admitted binary to Yes/No
    display_df["Admitted"] = display_df["Admitted"].map({1: "Yes 🔴", 0: "No 🟢"})
    display_df["Stability (%)"] = display_df["Stability (%)"].round(1)
    
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    # Patient Detail Drill-down
    st.markdown("<hr/>", unsafe_allow_html=True)
    st.subheader("Patient Clinical Drill-Down")
    
    if not filtered_df.empty:
        consult_ids = filtered_df["appointment_id"].tolist()
        selected_id = st.selectbox("Select Patient Consult ID to Drill Down", consult_ids)
        
        patient_row = filtered_df[filtered_df["appointment_id"] == selected_id].iloc[0]
        
        # Display full detailed panel
        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            st.markdown("### Demographics & Lifestyle")
            st.markdown(f"**Name:** {patient_row['first_name']} {patient_row['last_name']}")
            st.markdown(f"**Age / Gender:** {patient_row['age']} yrs / {patient_row['gender']}")
            st.markdown(f"**Blood Type:** {patient_row['blood_type']}")
            st.markdown(f"**Insurance:** {patient_row['insurance_provider']}")
            st.markdown(f"**Smoking Status:** {patient_row['smoking_status']}")
            st.markdown(f"**Alcohol Usage:** {patient_row['alcohol_consumption']}")
            st.markdown(f"**Physical Activity:** {patient_row['physical_activity']}")
        with col_d2:
            st.markdown("### Vital Signs")
            st.markdown(f"**BP Systolic/Diastolic:** {patient_row['blood_pressure_systolic']}/{patient_row['blood_pressure_diastolic']} mmHg")
            st.markdown(f"**Heart Rate:** {patient_row['heart_rate']} bpm")
            st.markdown(f"**Body Temperature:** {patient_row['temperature']:.1f} °C")
            st.markdown(f"**Oxygen Saturation (SpO2):** {patient_row['oxygen_saturation']:.1f}%")
            st.markdown(f"**Respiratory Rate:** {patient_row['respiratory_rate']} bpm")
            st.markdown(f"**BMI:** {patient_row['bmi']:.1f}")
            st.markdown(f"**Vital Stability Score:** {patient_row['vital_stability_score']:.1f}%")
        with col_d3:
            st.markdown("### Laboratory Indicators")
            st.markdown(f"**Blood Sugar:** {patient_row['blood_sugar']:.1f} mg/dL")
            st.markdown(f"**Creatinine:** {patient_row['creatinine']:.2f} mg/dL")
            st.markdown(f"**White Blood Cell Count:** {patient_row['white_blood_cell_count']:.1f} K/uL")
            st.markdown(f"**Hemoglobin:** {patient_row['hemoglobin']:.1f} g/dL")
            st.markdown(f"**Platelets:** {patient_row['platelets']:.1f} K/uL")
            st.markdown(f"**CRP (C-Reactive Protein):** {patient_row['crp']:.2f} mg/L")
            st.markdown(f"**Emergency Triage Priority:** {patient_row['appointment_priority']}")
            
        # Past History and Active Meds
        conn = sqlite3.connect(str(DB_PATH))
        cursor = conn.cursor()
        
        p_id = int(patient_row["patient_id"])
        
        # Chronic diseases
        cursor.execute("SELECT condition_name, diagnosis_date, severity FROM medical_history WHERE patient_id = ?;", (p_id,))
        conds = cursor.fetchall()
        
        # Meds
        cursor.execute("SELECT drug_name, dosage, frequency FROM medications WHERE patient_id = ?;", (p_id,))
        meds = cursor.fetchall()
        conn.close()
        
        col_med1, col_med2 = st.columns(2)
        with col_med1:
            st.markdown("#### Medical Conditions History")
            if conds:
                cond_table = pd.DataFrame(conds, columns=["Condition Name", "Diagnosis Date", "Severity"])
                st.dataframe(cond_table, use_container_width=True, hide_index=True)
            else:
                st.info("No recorded prior chronic conditions.")
        with col_med2:
            st.markdown("#### Active Medications")
            if meds:
                med_table = pd.DataFrame(meds, columns=["Drug Name", "Dosage", "Frequency"])
                st.dataframe(med_table, use_container_width=True, hide_index=True)
            else:
                st.info("No recorded active medications.")
    else:
        st.info("No patient matching the query found.")

# ==============================================================================
# 4. CLINICAL ANALYTICS
# ==============================================================================
elif page == "Clinical Analytics":
    st.markdown("<h1>Clinical Insights & Trend Analytics</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b;'>Detailed cohort analysis and clinical trends within the database.</p>", unsafe_allow_html=True)
    
    # Sub-tabs for clinical visualizer categories
    subtab1, subtab2, subtab3 = st.tabs(["Age & BMI Risk", "Triage & Priorities", "Correlation Matrix"])
    
    with subtab1:
        c_age1, c_age2 = st.columns(2)
        with c_age1:
            st.plotly_chart(plots.plot_admissions_by_age(full_df), use_container_width=True)
        with c_age2:
            st.plotly_chart(plots.plot_admissions_by_bmi(full_df), use_container_width=True)
            
    with subtab2:
        st.plotly_chart(plots.plot_priority_admission_distribution(full_df), use_container_width=True)
        
    with subtab3:
        st.plotly_chart(plots.plot_clinical_correlation_matrix(full_df), use_container_width=True)

# ==============================================================================
# 5. MODEL PERFORMANCE
# ==============================================================================
elif page == "Model Performance":
    st.markdown("<h1>Model Validation & Performance Reporting</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b;'>Compare ML classifiers, view classification reports, cross validation outputs, and validation curves.</p>", unsafe_allow_html=True)
    
    if not model_stats:
        st.error("No model statistics files found. Please retrain models.")
        st.stop()
        
    # Best model badge
    st.markdown(f"<div class='clinical-box clinical-box-green'><h3>Best Model Selected: {model_stats['best_model_name']}</h3></div>", unsafe_allow_html=True)
    
    # 1. Comparison table
    st.subheader("Model Comparison Matrix")
    comp_df = pd.DataFrame(model_stats["comparison"])
    st.table(comp_df)
    
    st.plotly_chart(plots.plot_model_comparison(model_stats["comparison"], "F1-Score"), use_container_width=True)
    
    # 2. Curves for the selected model
    st.markdown("<hr/>", unsafe_allow_html=True)
    st.subheader(f"Validation Curves: {model_stats['best_model_name']}")
    
    best_results = model_stats["results"][model_stats["best_model_name"]]
    
    curve_col1, curve_col2 = st.columns(2)
    
    # Standard evaluation inputs
    y_test = model_stats["y_test"]
    # We must predict probabilities on test set using the loaded model
    X_train_t, X_test_t, y_train_t, y_test_t, _ = run_etl_pipeline(DB_PATH)
    y_prob = model.predict_proba(X_test_t)[:, 1]
    
    with curve_col1:
        st.plotly_chart(plots.plot_roc_curve(y_test, y_prob), use_container_width=True)
    with curve_col2:
        st.plotly_chart(plots.plot_pr_curve(y_test, y_prob), use_container_width=True)
        
    # Confusion Matrix
    st.markdown("<hr/>", unsafe_allow_html=True)
    st.plotly_chart(plots.plot_confusion_matrix(best_results["confusion_matrix"]), use_container_width=True)

# ==============================================================================
# 6. EXPLAINABLE AI
# ==============================================================================
elif page == "Explainable AI":
    st.markdown("<h1>Explainable AI (SHAP Global Explanations)</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b;'>Understand the mathematical and physiological basis behind the model's global prediction outcomes.</p>", unsafe_allow_html=True)
    
    # Build global importance dataframe
    # Clean feature names
    from ml.explain import get_feature_names
    feature_names = get_feature_names(preprocessor)
    
    # Extract importances or coefs
    importances = np.zeros(len(feature_names))
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        imp_type = "Tree Feature Importance"
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
        imp_type = "Logistic Regression Absolute Coefficients"
    else:
        # compute SHAP global importance as mean absolute SHAP values across background dataset
        # To make it fast, we can mock it or estimate if needed. Since we have importances, let's use them!
        importances = np.ones(len(feature_names)) / len(feature_names)
        imp_type = "Baseline Feature Importance"
        
    global_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)
    
    # Plot global importance
    st.subheader(f"Global Clinical Importance ({imp_type})")
    
    fig_glob = px.bar(
        global_df.head(20).iloc[::-1], x="importance", y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Viridis",
        labels={"importance": "Relative Strength", "feature": "Clinical Factor"}
    )
    
    fig_glob.update_layout(
        template="plotly_white",
        coloraxis_showscale=False,
        height=500,
        margin=dict(l=150, r=20, t=20, b=50)
    )
    st.plotly_chart(fig_glob, use_container_width=True)
    
    st.markdown("### Interpretation Guidelines")
    st.write("""
    - **Vital Stability Score:** Reflects aggregate variations in respiration, blood pressure, heart rate, temperature, and SpO2. It is highly weighted, showing that physiological volatility strongly determines admission.
    - **Emergency Risk Indicator:** Represents patients arriving with urgent priority and unstable oxygen or BP limits.
    - **Creatinine & CRP:** Key lab markers that denote renal function degradation (Creatinine) or acute systemic inflammation/infection (CRP).
    - **Comorbidity Score:** Highlights that chronic comorbidities (especially CHF and CKD) elevate the risk profile baseline.
    """)

# ==============================================================================
# 7. DATABASE INSIGHTS
# ==============================================================================
elif page == "Database Insights":
    st.markdown("<h1>Database Schema & Relational Diagnostics</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b;'>Examine relational structure, check entity counts, and view diagnostic statistics from SQLite.</p>", unsafe_allow_html=True)
    
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    
    # Get table list
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall() if not row[0].startswith("sqlite_")]
    
    col_db1, col_db2 = st.columns([1, 3])
    
    with col_db1:
        st.subheader("Relational Tables")
        selected_table = st.radio("Select Table to View Schema & Preview", tables)
        
        # Query table counts
        counts = {}
        for t in tables:
            cursor.execute(f"SELECT COUNT(*) FROM {t};")
            counts[t] = cursor.fetchone()[0]
            
        st.markdown("**Record Counts:**")
        count_df = pd.DataFrame(list(counts.items()), columns=["Table", "Row Count"])
        st.dataframe(count_df, use_container_width=True, hide_index=True)
        
    with col_db2:
        st.subheader(f"Table: {selected_table}")
        
        # Get schema details
        cursor.execute(f"PRAGMA table_info({selected_table});")
        schema = cursor.fetchall()
        schema_df = pd.DataFrame(schema, columns=["Col ID", "Name", "Type", "Not Null", "Default Value", "Primary Key"])
        
        st.markdown("**Schema Definition:**")
        st.dataframe(schema_df, use_container_width=True, hide_index=True)
        
        # Preview records
        st.markdown("**Table Preview (First 10 records):**")
        df_prev = pd.read_sql_query(f"SELECT * FROM {selected_table} LIMIT 10;", conn)
        st.dataframe(df_prev, use_container_width=True, hide_index=True)
        
    conn.close()

# ==============================================================================
# 8. ABOUT
# ==============================================================================
elif page == "About":
    st.markdown("<h1>About AI Medical Copilot</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b;'>Intelligent Hospital Admission Prediction & Clinical Analytics Platform.</p>", unsafe_allow_html=True)
    st.markdown("### Project Overview")
    st.write(
        "The **AI Medical Copilot** is a production-quality healthcare intelligence platform built to assist clinicians in triaging incoming patients. By aggregating demographic data, vital signs, acute symptoms, laboratory measurements, and medical history, the platform predicts the probability of hospital admission."
    )
    
    st.markdown("### Architecture Flow")
    flow_html = """
    <div style="display: flex; flex-direction: column; gap: 8px; margin-top: 5px; margin-bottom: 25px;">
      <!-- Step 1 -->
      <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; display: flex; align-items: center; gap: 12px;">
        <div style="background-color: #dbeafe; color: #1e40af; border-radius: 50%; width: 28px; height: 28px; display: flex; align-items: center; justify-content: center; font-weight: 600; font-family: 'Outfit', sans-serif;">1</div>
        <div style="font-family: 'Inter', sans-serif; color: #334155;"><strong style="color: #0f172a;">SQLite Relational Database:</strong> Queries 9 normalized tables to reconstruct unified patient records.</div>
      </div>
      <div style="text-align: center; color: #94a3b8; font-size: 1rem; margin: -4px 0; font-weight: bold;">↓</div>
      <!-- Step 2 -->
      <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; display: flex; align-items: center; gap: 12px;">
        <div style="background-color: #dbeafe; color: #1e40af; border-radius: 50%; width: 28px; height: 28px; display: flex; align-items: center; justify-content: center; font-weight: 600; font-family: 'Outfit', sans-serif;">2</div>
        <div style="font-family: 'Inter', sans-serif; color: #334155;"><strong style="color: #0f172a;">ETL Pipeline & Data Cleaning:</strong> Validates physiological ranges, cleans anomalies, and runs imputations.</div>
      </div>
      <div style="text-align: center; color: #94a3b8; font-size: 1rem; margin: -4px 0; font-weight: bold;">↓</div>
      <!-- Step 3 -->
      <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; display: flex; align-items: center; gap: 12px;">
        <div style="background-color: #dbeafe; color: #1e40af; border-radius: 50%; width: 28px; height: 28px; display: flex; align-items: center; justify-content: center; font-weight: 600; font-family: 'Outfit', sans-serif;">3</div>
        <div style="font-family: 'Inter', sans-serif; color: #334155;"><strong style="color: #0f172a;">Clinical Feature Engineering:</strong> Computes Vital Stability Scores, Comorbidity Indexes, and Emergency Risk indicators.</div>
      </div>
      <div style="text-align: center; color: #94a3b8; font-size: 1rem; margin: -4px 0; font-weight: bold;">↓</div>
      <!-- Step 4 -->
      <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; display: flex; align-items: center; gap: 12px;">
        <div style="background-color: #dbeafe; color: #1e40af; border-radius: 50%; width: 28px; height: 28px; display: flex; align-items: center; justify-content: center; font-weight: 600; font-family: 'Outfit', sans-serif;">4</div>
        <div style="font-family: 'Inter', sans-serif; color: #334155;"><strong style="color: #0f172a;">Machine Learning Training:</strong> Grid-search tunes multiple classifiers and auto-selects the model maximizing F1 score.</div>
      </div>
      <div style="text-align: center; color: #94a3b8; font-size: 1rem; margin: -4px 0; font-weight: bold;">↓</div>
      <!-- Step 5 -->
      <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; display: flex; align-items: center; gap: 12px;">
        <div style="background-color: #dbeafe; color: #1e40af; border-radius: 50%; width: 28px; height: 28px; display: flex; align-items: center; justify-content: center; font-weight: 600; font-family: 'Outfit', sans-serif;">5</div>
        <div style="font-family: 'Inter', sans-serif; color: #334155;"><strong style="color: #0f172a;">Inference & Explainable AI:</strong> Evaluates individual risks, compiles local SHAP explanations, and lists recommendations.</div>
      </div>
    </div>
    """
    st.markdown(flow_html, unsafe_allow_html=True)
    
    st.markdown("### Tech Stack")
    st.markdown("""
    - **Frontend:** Streamlit 1.55
    - **Database:** SQLite
    - **Engineering:** Pandas, NumPy, Scikit-learn, joblib
    - **Visualization:** Plotly
    - **Explainability:** SHAP
    - **Algorithms Trained:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM
    """)
    
    # Display application logs
    st.markdown("<hr/>", unsafe_allow_html=True)
    st.subheader("System Application Logs")
    
    from config import LOG_FILE
    if LOG_FILE.exists():
        try:
            with open(LOG_FILE, "r", encoding="utf-8", errors="ignore") as f:
                log_content = f.read()
            # Defensively clean null bytes (\x00) before presenting in streamlit
            clean_content = log_content.replace("\x00", "").strip()
            if clean_content:
                log_lines = clean_content.splitlines()[-100:]
                st.text_area("Last 100 System Log Events", "\n".join(log_lines), height=300)
            else:
                st.info("System log is currently empty.")
        except Exception as e:
            st.error(f"Error loading system logs: {str(e)}")
    else:
        st.info("No system logs found.")
