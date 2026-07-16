import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve
from config import CLINICAL_BOUNDS

# Colors for clinical visualization
COLOR_PRIMARY = "#3b82f6"  # Blue
COLOR_SUCCESS = "#10b981"  # Green
COLOR_WARNING = "#f59e0b"  # Amber
COLOR_DANGER = "#ef4444"   # Red
COLOR_NEUTRAL = "#64748b"  # Slate

# PLOTLY TEMPLATE DEFAULT
PLOTLY_TEMPLATE = "plotly_white"

def plot_kpi_gauge(prob: float, title: str = "Admission Probability") -> go.Figure:
    """Generate a clean semicircular dial gauge for patient risk probability."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 20, 'family': 'Outfit'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': COLOR_PRIMARY, 'thickness': 0.25},
            'bgcolor': "#f1f5f9",
            'borderwidth': 1,
            'bordercolor': "#cbd5e1",
            'steps': [
                {'range': [0, 30], 'color': 'rgba(16, 185, 129, 0.15)'},   # Low (Green)
                {'range': [30, 70], 'color': 'rgba(245, 158, 11, 0.15)'},  # Med (Amber)
                {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.15)'}   # High (Red)
            ],
            'threshold': {
                'line': {'color': COLOR_DANGER, 'width': 3},
                'thickness': 0.75,
                'value': prob * 100
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=50, b=20),
        height=220
    )
    return fig

def plot_local_shap(explanation_df: pd.DataFrame, max_features: int = 10) -> go.Figure:
    """Create a Plotly horizontal bar chart for a single patient's SHAP values."""
    df_plot = explanation_df.head(max_features).copy()
    
    # Sort so highest absolute values are at the top in horizontal plot
    df_plot = df_plot.iloc[::-1]
    
    # Assign colors based on positive/negative SHAP values
    colors = [COLOR_DANGER if val > 0 else COLOR_SUCCESS for val in df_plot["shap_value"]]
    
    fig = go.Figure(go.Bar(
        x=df_plot["shap_value"],
        y=df_plot["feature"],
        orientation='h',
        marker_color=colors,
        hovertemplate="Feature: %{y}<br>SHAP Value: %{x:.4f}<extra></extra>"
    ))
    
    fig.update_layout(
        title={
            'text': f"Top {max_features} Clinical Indicators Shifting Risk",
            'font': {'family': 'Outfit', 'size': 16}
        },
        xaxis_title="◀ Decreases Admission Probability  |  Increases Admission Probability ▶",
        yaxis_title="",
        template=PLOTLY_TEMPLATE,
        height=400,
        margin=dict(l=150, r=20, t=50, b=50)
    )
    
    # Add vertical line at 0
    fig.add_shape(
        type="line",
        x0=0, y0=-0.5, x1=0, y1=len(df_plot) - 0.5,
        line=dict(color="#94a3b8", width=1, dash="dash")
    )
    
    return fig

def plot_confusion_matrix(cm_list: list) -> go.Figure:
    """Generate a clean Plotly confusion matrix heatmap."""
    cm = np.array(cm_list)
    x = ["Predicted Discharged", "Predicted Admitted"]
    y = ["Actual Discharged", "Actual Admitted"]
    
    # Text values inside cells
    z_text = [[str(val) for val in row] for row in cm]
    
    fig = px.imshow(
        cm, x=x, y=y, 
        aspect="auto",
        color_continuous_scale=[[0, "#f8fafc"], [1, COLOR_PRIMARY]],
        text_auto=True
    )
    
    fig.update_layout(
        title={
            'text': "Confusion Matrix",
            'font': {'family': 'Outfit', 'size': 16}
        },
        template=PLOTLY_TEMPLATE,
        coloraxis_showscale=False,
        height=320,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

def plot_roc_curve(y_test: list, y_prob: list) -> go.Figure:
    """Generate a beautiful ROC curve Plotly chart."""
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    
    fig = go.Figure()
    
    # ROC Line
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name='ROC Curve',
        line=dict(color=COLOR_PRIMARY, width=3),
        hovertemplate="FPR: %{x:.4f}<br>TPR: %{y:.4f}<extra></extra>"
    ))
    
    # Diagonal Baseline
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color=COLOR_NEUTRAL, width=1, dash='dash'),
        showlegend=False
    ))
    
    fig.update_layout(
        title={
            'text': "Receiver Operating Characteristic (ROC) Curve",
            'font': {'family': 'Outfit', 'size': 16}
        },
        xaxis_title="False Positive Rate (FPR)",
        yaxis_title="True Positive Rate (TPR)",
        xaxis=dict(range=[-0.01, 1.01]),
        yaxis=dict(range=[-0.01, 1.01]),
        template=PLOTLY_TEMPLATE,
        height=350,
        margin=dict(l=20, r=20, t=50, b=50),
        legend=dict(x=0.7, y=0.1, borderwidth=1)
    )
    return fig

def plot_pr_curve(y_test: list, y_prob: list) -> go.Figure:
    """Generate a Precision-Recall curve Plotly chart."""
    precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=recall, y=precision,
        mode='lines',
        name='PR Curve',
        line=dict(color=COLOR_SUCCESS, width=3),
        hovertemplate="Recall: %{x:.4f}<br>Precision: %{y:.4f}<extra></extra>"
    ))
    
    fig.update_layout(
        title={
            'text': "Precision-Recall (PR) Curve",
            'font': {'family': 'Outfit', 'size': 16}
        },
        xaxis_title="Recall (Sensitivity)",
        yaxis_title="Precision (PPV)",
        xaxis=dict(range=[-0.01, 1.01]),
        yaxis=dict(range=[-0.01, 1.01]),
        template=PLOTLY_TEMPLATE,
        height=350,
        margin=dict(l=20, r=20, t=50, b=50),
        legend=dict(x=0.1, y=0.1, borderwidth=1)
    )
    return fig

def plot_model_comparison(comparison_table: list, metric: str = "F1-Score") -> go.Figure:
    """Plot performance metric comparison between algorithms."""
    df = pd.DataFrame(comparison_table)
    df[metric] = df[metric].astype(float)
    df = df.sort_values(by=metric, ascending=True)
    
    fig = px.bar(
        df, x=metric, y="Model",
        orientation="h",
        color=metric,
        color_continuous_scale=[[0, "#93c5fd"], [1, COLOR_PRIMARY]]
    )
    
    fig.update_layout(
        title={
            'text': f"Algorithm Comparison ({metric})",
            'font': {'family': 'Outfit', 'size': 16}
        },
        xaxis_title=metric,
        yaxis_title="",
        template=PLOTLY_TEMPLATE,
        coloraxis_showscale=False,
        height=300,
        margin=dict(l=120, r=20, t=50, b=50)
    )
    return fig

# CLINICAL INSIGHTS CHARTS FOR ANALYTICS TAB

def plot_admissions_by_age(df: pd.DataFrame) -> go.Figure:
    """Generate bar chart showing admission rates across structured age groups."""
    df = df.copy()
    bins = [0, 18, 35, 50, 65, 80, 120]
    labels = ["0-17", "18-34", "35-49", "50-64", "65-79", "80+"]
    df["Age Group"] = pd.cut(df["age"], bins=bins, labels=labels)
    
    # Calculate admission rates
    grouped = df.groupby("Age Group", observed=False)["admitted"].mean().reset_index()
    grouped["admitted"] = grouped["admitted"] * 100
    
    fig = px.bar(
        grouped, x="Age Group", y="admitted",
        labels={"admitted": "Admission Rate (%)"},
        color_discrete_sequence=[COLOR_PRIMARY]
    )
    
    fig.update_layout(
        title={
            'text': "Hospital Admission Rates by Patient Age Group",
            'font': {'family': 'Outfit', 'size': 16}
        },
        yaxis_title="Admission Probability (%)",
        xaxis_title="Patient Age Category",
        template=PLOTLY_TEMPLATE,
        height=320,
        margin=dict(l=20, r=20, t=50, b=50)
    )
    return fig

def plot_admissions_by_bmi(df: pd.DataFrame) -> go.Figure:
    """Generate bar chart showing admission rates across standard BMI classes."""
    df = df.copy()
    
    def get_bmi_cat(bmi):
        if bmi < 18.5: return "Underweight (<18.5)"
        elif bmi < 25.0: return "Normal Weight (18.5-24.9)"
        elif bmi < 30.0: return "Overweight (25-29.9)"
        else: return "Obese (≥30.0)"
        
    df["BMI Class"] = df["bmi"].apply(get_bmi_cat)
    order = ["Underweight (<18.5)", "Normal Weight (18.5-24.9)", "Overweight (25-29.9)", "Obese (≥30.0)"]
    
    grouped = df.groupby("BMI Class")["admitted"].mean().reset_index()
    grouped["admitted"] = grouped["admitted"] * 100
    
    # Order categories
    grouped["BMI Class"] = pd.Categorical(grouped["BMI Class"], categories=order, ordered=True)
    grouped = grouped.sort_values("BMI Class")
    
    fig = px.bar(
        grouped, x="BMI Class", y="admitted",
        labels={"admitted": "Admission Rate (%)"},
        color_discrete_sequence=[COLOR_WARNING]
    )
    
    fig.update_layout(
        title={
            'text': "Hospital Admission Rates by BMI Class",
            'font': {'family': 'Outfit', 'size': 16}
        },
        yaxis_title="Admission Probability (%)",
        xaxis_title="",
        template=PLOTLY_TEMPLATE,
        height=320,
        margin=dict(l=20, r=20, t=50, b=50)
    )
    return fig

def plot_clinical_correlation_matrix(df: pd.DataFrame) -> go.Figure:
    """Generate correlation heatmap of continuous physiological clinical variables."""
    cols = ["age", "bmi", "blood_pressure_systolic", "heart_rate", "temperature", 
            "oxygen_saturation", "respiratory_rate", "blood_sugar", "creatinine", "crp", "admitted"]
    corr = df[cols].corr()
    
    fig = px.imshow(
        corr,
        x=cols, y=cols,
        color_continuous_scale="RdBu",
        zmin=-1.0, zmax=1.0,
        text_auto=".2f"
    )
    
    fig.update_layout(
        title={
            'text': "Clinical Indicator Correlation Matrix",
            'font': {'family': 'Outfit', 'size': 16}
        },
        template=PLOTLY_TEMPLATE,
        height=500,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

def plot_admission_trends(df: pd.DataFrame) -> go.Figure:
    """Generate line chart of cumulative and daily admissions by appointment date."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["appointment_date"])
    
    daily = df.groupby("date")["admitted"].agg(["count", "sum"]).reset_index()
    daily.columns = ["date", "total_patients", "admissions"]
    daily = daily.sort_values(by="date")
    
    # Apply moving average to smooth seasonality
    daily["smoothed_admissions"] = daily["admissions"].rolling(window=7, min_periods=1).mean()
    daily["smoothed_total"] = daily["total_patients"].rolling(window=7, min_periods=1).mean()
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=daily["date"], y=daily["smoothed_total"],
        mode='lines',
        name='Total Consultations (7-day MA)',
        line=dict(color=COLOR_NEUTRAL, width=2, dash='dot')
    ))
    
    fig.add_trace(go.Scatter(
        x=daily["date"], y=daily["smoothed_admissions"],
        mode='lines',
        name='Admissions (7-day MA)',
        line=dict(color=COLOR_PRIMARY, width=3)
    ))
    
    fig.update_layout(
        title={
            'text': "Patient Consultation & Admission Trends Over Time",
            'font': {'family': 'Outfit', 'size': 16}
        },
        xaxis_title="Timeline",
        yaxis_title="Count",
        template=PLOTLY_TEMPLATE,
        height=320,
        margin=dict(l=20, r=20, t=50, b=50),
        legend=dict(x=0.01, y=0.98, bgcolor="rgba(255,255,255,0.7)")
    )
    return fig

def plot_priority_admission_distribution(df: pd.DataFrame) -> go.Figure:
    """Plot stacked bar chart of appointment priority vs. admission outcome."""
    grouped = df.groupby(["appointment_priority", "admitted"]).size().reset_index(name="counts")
    grouped["admitted_str"] = grouped["admitted"].map({0: "Discharged", 1: "Admitted"})
    
    fig = px.bar(
        grouped, x="appointment_priority", y="counts",
        color="admitted_str",
        labels={"counts": "Number of Patients", "appointment_priority": "Appointment Priority"},
        color_discrete_map={"Discharged": COLOR_SUCCESS, "Admitted": COLOR_DANGER},
        category_orders={"appointment_priority": ["Routine", "Urgent", "Emergency"]}
    )
    
    fig.update_layout(
        title={
            'text': "Patient Outcomes by Appointment Priority",
            'font': {'family': 'Outfit', 'size': 16}
        },
        xaxis_title="Appointment Urgency",
        yaxis_title="Patient Volume",
        template=PLOTLY_TEMPLATE,
        height=320,
        margin=dict(l=20, r=20, t=50, b=50)
    )
    return fig
