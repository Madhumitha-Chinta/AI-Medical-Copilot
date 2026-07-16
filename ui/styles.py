import streamlit as st

def inject_custom_css() -> None:
    """Inject custom Google Fonts and custom CSS for enterprise dashboard styling."""
    css = """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700&display=swap');

        /* Force App Light Theme Background */
        .stApp, div[data-testid="stAppViewContainer"] {
            background-color: #f8fafc !important; /* Soft clinical grey/blue */
        }
        
        /* Headers & Text colors */
        h1, h2, h3, h4, h5, h6 {
            font-family: 'Outfit', sans-serif !important;
            font-weight: 600 !important;
            color: #0f172a !important; /* Slate 900 */
        }
        
        p, label, li {
            font-family: 'Inter', sans-serif !important;
            color: #334155 !important; /* Slate 700 */
        }
        
        /* Force code blocks back to standard high-contrast readable colors */
        code, pre, code * {
            color: #e2e8f0 !important; /* Light text for dark code box */
        }
        
        /* High-contrast styling for logs text area console */
        textarea {
            color: #0f172a !important;
            background-color: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            font-family: monospace !important;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #ffffff !important; /* Pure White */
            border-right: 1px solid #e2e8f0 !important;
        }
        
        /* Sidebar texts and radio selections */
        section[data-testid="stSidebar"] * {
            color: #334155 !important;
        }
        section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
            color: #0f172a !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {
            color: #334155 !important;
            font-weight: 500 !important;
            font-size: 0.95rem !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-selected="true"] p {
            color: #2563eb !important; /* Blue 600 for active tab */
            font-weight: 600 !important;
        }

        /* Border Container Styling (replaces old custom-card HTML wrapper) */
        div[data-testid="stVerticalBlockBorder"] {
            background-color: #ffffff !important;
            border: 1px solid #e2e8f0 !important;
            border-radius: 12px !important;
            padding: 1.5rem !important;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.02), 0 2px 4px -2px rgba(0, 0, 0, 0.02) !important;
            margin-bottom: 1.25rem !important;
        }
        
        /* Metric cards */
        .kpi-card {
            background-color: #ffffff !important;
            padding: 1.5rem !important;
            border-radius: 12px !important;
            border: 1px solid #e2e8f0 !important;
            box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05), 0 1px 2px -1px rgba(0, 0, 0, 0.05) !important;
            margin-bottom: 1rem !important;
            display: flex !important;
            flex-direction: column !important;
        }
        
        .kpi-label {
            font-size: 0.875rem !important;
            color: #64748b !important; /* Slate 500 */
            font-weight: 500 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.05em !important;
            margin-bottom: 0.25rem !important;
        }
        
        .kpi-value {
            font-size: 1.875rem !important;
            font-family: 'Outfit', sans-serif !important;
            color: #0f172a !important;
            font-weight: 700 !important;
            margin-bottom: 0.25rem !important;
        }
        
        .kpi-delta {
            font-size: 0.8125rem !important;
            font-weight: 600 !important;
            display: flex !important;
            align-items: center !important;
        }
        
        .kpi-delta-up {
            color: #ef4444 !important; /* Red 500 */
        }
        
        .kpi-delta-down {
            color: #10b981 !important; /* Emerald 500 */
        }
        
        /* Risk Badges */
        .risk-badge {
            display: inline-flex !important;
            align-items: center !important;
            padding: 0.25rem 0.75rem !important;
            border-radius: 9999px !important;
            font-size: 0.75rem !important;
            font-weight: 600 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.025em !important;
        }
        
        .risk-badge-low {
            background-color: #d1fae5 !important;
            color: #065f46 !important;
        }
        
        .risk-badge-med {
            background-color: #fef3c7 !important;
            color: #92400e !important;
        }
        
        .risk-badge-high {
            background-color: #fee2e2 !important;
            color: #991b1b !important;
        }
        
        /* Custom clinical result container */
        .clinical-box {
            background-color: #f8fafc !important;
            border-left: 4px solid #3b82f6 !important; /* Blue 500 */
            padding: 1.25rem !important;
            border-radius: 0 8px 8px 0 !important;
            margin-bottom: 1.25rem !important;
        }
        
        .clinical-box-red {
            background-color: #fff5f5 !important;
            border-left: 4px solid #ef4444 !important;
        }
        
        .clinical-box-orange {
            background-color: #fffaf0 !important;
            border-left: 4px solid #f97316 !important;
        }
        
        .clinical-box-green {
            background-color: #f0fdf4 !important;
            border-left: 4px solid #22c55e !important;
        }
        
        /* Custom list style */
        .action-list {
            margin-top: 0.5rem !important;
            padding-left: 1.25rem !important;
        }
        .action-list li {
            margin-bottom: 0.25rem !important;
            color: #334155 !important;
        }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

def render_kpi_card(label: str, value: str, delta: str = "", delta_type: str = "neutral") -> str:
    """Generate HTML code for a custom KPI card."""
    delta_class = ""
    delta_symbol = ""
    if delta:
        if delta_type == "increase":
            delta_class = "kpi-delta kpi-delta-up"
            delta_symbol = "▲ "
        elif delta_type == "decrease":
            delta_class = "kpi-delta kpi-delta-down"
            delta_symbol = "▼ "
        else:
            delta_class = "kpi-delta"
            
    html = f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {f'<div class="{delta_class}">{delta_symbol}{delta}</div>' if delta else ''}
    </div>
    """
    return html
