# AI Medical Copilot: Intelligent Hospital Admission Prediction & Clinical Analytics Platform

AI Medical Copilot is an end-to-end clinical decision support platform and analytical dashboard designed to predict whether an incoming patient requires hospital admission. It operates on a normalized SQLite database containing patient records, clinical vitals, laboratory tests, medical history, and appointments, combining statistical risk engineering with state-of-the-art machine learning models (Logistic Regression, Random Forest, XGBoost, and LightGBM) and model explainability (SHAP).

The platform features a custom-styled Streamlit interface that functions like enterprise clinical software rather than a prototype.

---

## 🏛️ System Architecture

```mermaid
graph TD
    A[Relational DB: hospital.db] -->|SQL Extract Joins| B[ETL Pipeline]
    B -->|Outlier Capping & Imputation| C[Clinical Feature Engineering]
    C -->|ColumnTransformer Preprocessing| D[Preprocessed Vectors]
    D -->|GridSearchCV Optimization| E[ML Training & Comparison]
    E -->|Auto-Selection by F1| F[Fitted Model & Preprocessors]
    F -->|Inference Engine| G[Streamlit Dashboard Interface]
    G -->|SHAP Explainability| H[Clinical Recommendation Report]
```

---

## ✨ Features

- **Relational SQL Database:** 9 normalized tables (`patients`, `doctors`, `departments`, `appointments`, `admissions`, `medical_history`, `lab_reports`, `vital_signs`, `medications`) with full referential integrity and indexes.
- **Realistic Data Generation:** Simulates clinical correlations (e.g. low SpO2 and high respiration rates mapping to respiratory distress, and high comorbidities compounding baseline risk) to generate realistic prediction patterns.
- **Clinical Feature Engineering:** Computes clinical composite features including:
  - *Vital Stability Score:* Subtracts penalty deviations from normal ranges across Systolic BP, Diastolic BP, Heart Rate, Temperature, SpO2, and Respiratory Rate.
  - *Chronic Disease Index & Comorbidity Score:* Weights active conditions by clinical severity.
  - *Emergency Risk Indicator & Lifestyle Risk.*
- **ML Classifiers & Tuning:** Trains and compares Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, and LightGBM. Uses 5-fold cross-validated grid search to optimize F1-score and serializes the best model.
- **Explainable AI (SHAP):** Uses SHAP values locally to explain which physiological parameters shifted the patient's individual risk probability.
- **Interactive clinical dashboard:** A multi-tab layout including:
  1. *Home Dashboard:* Key performance indicators, daily trends, and critical patient alerts.
  2. *Patient Prediction:* Interactive clinician input form with gauges, recommendations, and local SHAP factor plots.
  3. *Patient Explorer:* Consultations catalog with name search, filter criteria, and detailed patient drill-downs.
  4. *Clinical Analytics:* Cohort metrics (Age, BMI, Triage priorities, and correlation matrices).
  5. *Model Performance:* Confusion matrix heatmaps, ROC, and Precision-Recall curves.
  6. *Explainable AI & Database Insights:* Global model importances and SQLite schema previews.

---

## 🛠️ Tech Stack

- **Backend Logic:** Python 3.11
- **Database:** SQLite
- **Engineering & Processing:** Pandas, NumPy, Scikit-learn, SciPy, joblib
- **Modeling:** XGBoost, LightGBM
- **Explainable AI:** SHAP
- **Dashboard Interface:** Streamlit (1.55)
- **Visualization:** Plotly, Matplotlib

---

## 📂 Project Structure

```
madhu/
│
├── app.py                      # Main Streamlit dashboard interface
├── config.py                   # Shared configuration, boundaries & paths
├── verify_pipeline.py          # Relational and pipeline diagnostic checker
├── requirements.txt            # System dependencies
├── README.md                   # Project documentation
│
├── database/                   # Database creation & simulation
│   ├── __init__.py
│   ├── schema.py               # Relational SQL schema definitions
│   └── generator.py            # Simulated patient clinical records generator
│
├── data_engineering/           # Data preprocessors
│   ├── __init__.py
│   ├── etl.py                  # Imputations, outlier capping, transformations
│   └── features.py             # Vital stability & comorbidity scores
│
├── ml/                         # Machine learning models
│   ├── __init__.py
│   ├── train.py                # Hyperparameter grid search & selector
│   ├── predict.py              # Single patient predictor & clinical actions
│   └── explain.py              # Local/Global SHAP explainers
│
├── ui/                         # User interface utilities
│   ├── __init__.py
│   ├── styles.py               # Custom CSS style sheets & KPI widgets
│   └── plots.py                # Interactive Plotly visualizers
│
├── logs/                       # Application logs
└── models/                     # Saved pkl files (preprocessor, model, stats)
```

---

## 🚀 Getting Started

### 1. Installation

Clone the repository and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Initial Setup (Automatic)
The platform will automatically generate database and model assets on first startup if they do not exist. Alternatively, you can run the diagnostic script to build assets and verify everything manually:
```bash
python verify_pipeline.py
```
This runs import checks, database creation, ETL engineering, model comparison selection, and test inference to ensure the environment is ready.

### 3. Launching the App
Run the Streamlit frontend dashboard locally:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🔮 Future Enhancements

1. **Multi-Patient Batch Upload:** Enable uploading CSV clinical logs for cohort risk screening.
2. **HL7/FHIR Integration:** Support parsing FHIR patient resource feeds directly.
3. **Deep Learning:** Train a TabNet model for non-linear clinical representation.
