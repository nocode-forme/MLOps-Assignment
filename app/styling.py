"""
styling.py
----------
Custom CSS injection, header rendering, risk color constants,
and design components for the CardioScreen Streamlit app.
"""

import streamlit as st

# Risk Color Constants
RISK_HIGH = "#DC2626"
RISK_LOW = "#16A34A"
RISK_MODERATE = "#D97706"
TEAL_PRIMARY = "#0F766E"
TEAL_DARK = "#115E59"


def inject_custom_css() -> None:
    """Injects custom CSS for clean, professional clinical dashboard styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background-color: #0B1120;
            color: #E2E8F0;
        }

        [data-testid="stHeader"] {
            background-color: #0B1120;
        }

        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        label,
        .stCaption {
            color: #CBD5E1;
        }

        /* Top Header Styling */
        .header-container {
            background: linear-gradient(135deg, #0F766E 0%, #115E59 50%, #0D9488 100%);
            color: white;
            padding: 1.25rem 1.75rem;
            border-radius: 1rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 15px -3px rgba(15, 118, 110, 0.15), 0 4px 6px -2px rgba(15, 118, 110, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.2);
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
        }

        .header-title-group {
            display: flex;
            align-items: center;
            gap: 0.875rem;
        }

        .header-icon {
            width: 44px;
            height: 44px;
            border-radius: 0.75rem;
            background: rgba(255, 255, 255, 0.18);
            backdrop-filter: blur(6px);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.5rem;
            border: 1px solid rgba(255, 255, 255, 0.25);
            box-shadow: inset 0 1px 1px rgba(255, 255, 255, 0.3);
        }

        .header-title {
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 800;
            font-size: 1.65rem;
            margin: 0;
            color: white;
            letter-spacing: -0.02em;
            line-height: 1.1;
        }

        .header-subtitle {
            color: #CCFBF1;
            font-size: 0.875rem;
            font-weight: 500;
            margin-top: 0.2rem;
        }

        .header-chips {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }

        .chip {
            background: rgba(0, 0, 0, 0.25);
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.2);
            color: rgba(255, 255, 255, 0.95);
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.35rem 0.85rem;
            border-radius: 9999px;
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
        }

        .chip-live {
            background: rgba(16, 185, 129, 0.2);
            color: #A7F3D0;
            border-color: rgba(16, 185, 129, 0.3);
        }

        /* Bordered Container Card Overrides */
        div[data-testid="stVerticalBlock"] > div[data-testid="stContainer"] {
            background-color: #111827 !important;
            border-radius: 1rem !important;
            border: 1px solid #263449 !important;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.3) !important;
            padding: 1.25rem !important;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-testid="stNumberInput"] > div {
            background-color: #172033;
            border-color: #334155;
            color: #E2E8F0;
        }

        div[data-baseweb="select"] svg {
            fill: #94A3B8;
        }

        /* Buttons Styling */
        div.stButton > button {
            border-radius: 0.75rem;
            font-weight: 600;
            transition: all 0.15s ease-in-out;
            font-size: 0.85rem;
        }

        div.stButton > button:hover {
            border-color: #0F766E;
            color: #5EEAD4;
        }

        /* Result Labels */
        .result-label {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2.25rem;
            font-weight: 800;
            margin-top: 0.25rem;
            letter-spacing: -0.02em;
        }

        .result-label.high {
            color: #DC2626;
        }

        .result-label.low {
            color: #16A34A;
        }

        .result-caption {
            font-size: 0.875rem;
            font-weight: 600;
            color: #94A3B8;
            margin-top: 0.25rem;
        }

        /* Reliability Warning Strip */
        .reliability-strip {
            background-color: #3A2E13;
            border: 1px solid #785A18;
            border-left: 4px solid #F59E0B;
            border-radius: 0.75rem;
            padding: 0.875rem 1.125rem;
            color: #FDE68A;
            font-size: 0.8rem;
            line-height: 1.45;
            margin-top: 1rem;
            display: flex;
            align-items: flex-start;
            gap: 0.625rem;
        }

        /* Metric Stat Blocks */
        .stat-block {
            background: #172033;
            border: 1px solid #334155;
            border-radius: 0.75rem;
            padding: 1rem;
            text-align: center;
        }
        .stat-block .value {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.75rem;
            font-weight: 800;
            color: #F8FAFC;
        }
        .stat-block .label {
            font-size: 0.75rem;
            font-weight: 700;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-top: 0.25rem;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #263449;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(subtitle: str, model_chip: str = "Model: heart_disease_classifier v1") -> None:
    """Renders the top gradient header matching the AI Studio prototype."""
    st.markdown(
        f"""
        <div class="header-container">
            <div class="header-title-group">
                <div class="header-icon">🫀</div>
                <div>
                    <div style="display: flex; align-items: center; gap: 0.5rem;">
                        <h1 class="header-title">CardioScreen</h1>
                        <span class="chip chip-live">● Live Pipeline</span>
                    </div>
                    <div class="header-subtitle">{subtitle}</div>
                </div>
            </div>
            <div class="header-chips">
                <div class="chip">⚙️ {model_chip}</div>
                <div class="chip">🌿 MLflow Run: #4a8f9</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
