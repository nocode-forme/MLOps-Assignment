"""
app.py
------
CardioScreen - Streamlit MLOps Heart Disease Prediction Tool
Web Application (IT3385 Machine Learning Operations)
"""

import io
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model_utils import (
    CATEGORICAL_OPTIONS,
    FEATURE_COLUMNS,
    get_model,
    predict,
    validate_columns,
    validate_and_process_batch,
    generate_csv_template,
    INITIAL_PATIENT,
    DATASET_STATS,
    TEAM_DATASETS,
    VALIDATED_AUC,
    RELIABILITY_NOTE,
    generate_synthetic_eda_dataframe,
)
from styling import (
    RISK_HIGH,
    RISK_LOW,
    RISK_MODERATE,
    inject_custom_css,
    render_header,
)

def render():
    st.set_page_config(
        page_title="CardioScreen • MLOps Heart Disease Prediction",
        page_icon="🫀",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    
    # Warm model pipeline
    try:
        get_model()
    except Exception:
        pass
    
    
    # ----------------------------------------------------------------------
    # Plotly Helper Visualizations
    # ----------------------------------------------------------------------
    def create_plotly_gauge(score_percent: float, is_high_risk: bool, label: str):
        """Generates an interactive Plotly semi-circle risk gauge meter."""
        bar_color = RISK_HIGH if is_high_risk else RISK_LOW
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score_percent,
                number={'suffix': "%", 'font': {'size': 36, 'family': 'Space Grotesk', 'color': bar_color}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94A3B8"},
                    'bar': {'color': bar_color, 'thickness': 0.3},
                    'bgcolor': "#1E293B",
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 35], 'color': "#12352F"},
                        {'range': [35, 50], 'color': "#3A2E13"},
                        {'range': [50, 70], 'color': "#3D281A"},
                        {'range': [70, 100], 'color': "#401D24"},
                    ],
                },
            )
        )
        fig.update_layout(
            height=180,
            margin=dict(l=15, r=15, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif"),
        )
        return fig
    
    
    # ----------------------------------------------------------------------
    # Sidebar Navigation
    # ----------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            """
            <div style="display: flex; align-items: center; gap: 0.75rem; padding-bottom: 0.75rem; border-bottom: 1px solid #263449; margin-bottom: 1rem;">
                <div style="background-color: #0F766E; color: white; width: 38px; height: 38px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 20px; font-weight: bold;">🫀</div>
                <div>
                    <div style="font-family: 'Space Grotesk', sans-serif; font-weight: 800; font-size: 1.15rem; color: #F8FAFC; line-height: 1.1;">CardioScreen</div>
                    <div style="font-size: 0.725rem; color: #94A3B8;">MLOps Clinical Inference</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    
        st.caption("📌 **NAVIGATION**")
        page = st.radio(
            label="Navigation",
            options=[
                "Single Prediction",
                "Batch Prediction",
            ],
            label_visibility="collapsed",
        )
    
        st.divider()
        st.caption("IT3385 Machine Learning Operations")
    
    
    # ----------------------------------------------------------------------
    # 1. Single Prediction Page
    # ----------------------------------------------------------------------
    def render_single_prediction_page() -> None:
        render_header(
            subtitle="Single-patient real-time risk screening",
            model_chip="Model: heart_disease_classifier v1 (heart_disease_pipeline.pkl)",
        )
    
        if "patient_input" not in st.session_state:
            st.session_state["patient_input"] = INITIAL_PATIENT.copy()
    
        current_input = st.session_state["patient_input"]
    
        left, right = st.columns([1, 1], gap="medium")
    
        with left:
            with st.container(border=True):
                st.markdown("#### Patient details")
                st.caption("Complete the fields below to run a quick screening for a single patient.")
    
                col_a, col_b = st.columns(2)
                with col_a:
                    age = st.slider("Age", min_value=18, max_value=89, value=int(current_input["Age"]))
                    gender = st.selectbox(
                        "Gender",
                        CATEGORICAL_OPTIONS["Gender"],
                        index=CATEGORICAL_OPTIONS["Gender"].index(current_input["Gender"])
                        if current_input["Gender"] in CATEGORICAL_OPTIONS["Gender"] else 0,
                    )
                    blood_pressure = st.selectbox(
                        "Blood Pressure",
                        CATEGORICAL_OPTIONS["Blood Pressure"],
                        index=CATEGORICAL_OPTIONS["Blood Pressure"].index(current_input["Blood Pressure"])
                        if current_input["Blood Pressure"] in CATEGORICAL_OPTIONS["Blood Pressure"] else 0,
                    )
                    cholesterol = st.selectbox(
                        "Cholesterol",
                        CATEGORICAL_OPTIONS["Cholesterol"],
                        index=CATEGORICAL_OPTIONS["Cholesterol"].index(current_input["Cholesterol"])
                        if current_input["Cholesterol"] in CATEGORICAL_OPTIONS["Cholesterol"] else 0,
                    )
                    glucose = st.selectbox(
                        "Glucose",
                        CATEGORICAL_OPTIONS["Glucose"],
                        index=CATEGORICAL_OPTIONS["Glucose"].index(current_input["Glucose"])
                        if current_input["Glucose"] in CATEGORICAL_OPTIONS["Glucose"] else 0,
                    )
    
                with col_b:
                    bmi = st.slider("BMI", min_value=18.0, max_value=40.0, value=float(current_input["BMI"]), step=0.1)
                    smoking = st.selectbox(
                        "Smoking",
                        CATEGORICAL_OPTIONS["Smoking"],
                        index=CATEGORICAL_OPTIONS["Smoking"].index(current_input["Smoking"])
                        if current_input["Smoking"] in CATEGORICAL_OPTIONS["Smoking"] else 0,
                    )
                    alcohol = st.selectbox(
                        "Alcohol Consumption",
                        CATEGORICAL_OPTIONS["Alcohol Consumption"],
                        index=CATEGORICAL_OPTIONS["Alcohol Consumption"].index(current_input["Alcohol Consumption"])
                        if current_input["Alcohol Consumption"] in CATEGORICAL_OPTIONS["Alcohol Consumption"] else 0,
                    )
                    exercise = st.selectbox(
                        "Exercise (regular)",
                        CATEGORICAL_OPTIONS["Exercise"],
                        index=CATEGORICAL_OPTIONS["Exercise"].index(current_input["Exercise"])
                        if current_input["Exercise"] in CATEGORICAL_OPTIONS["Exercise"] else 0,
                    )
                    family_history = st.selectbox(
                        "Family History",
                        CATEGORICAL_OPTIONS["Family History"],
                        index=CATEGORICAL_OPTIONS["Family History"].index(current_input["Family History"])
                        if current_input["Family History"] in CATEGORICAL_OPTIONS["Family History"] else 0,
                    )
    
                c_btn1, c_btn2 = st.columns([3, 1])
                with c_btn1:
                    run = st.button("🩺 Run Screening", use_container_width=True, type="primary")
                with c_btn2:
                    if st.button("Reset", use_container_width=True):
                        st.session_state["patient_input"] = INITIAL_PATIENT.copy()
                        st.rerun()
    
                st.session_state["patient_input"] = {
                    "Age": age,
                    "Gender": gender,
                    "Blood Pressure": blood_pressure,
                    "Cholesterol": cholesterol,
                    "Glucose": glucose,
                    "Smoking": smoking,
                    "Alcohol Consumption": alcohol,
                    "Exercise": exercise,
                    "BMI": bmi,
                    "Family History": family_history,
                }
    
        with right:
            with st.container(border=True):
                st.markdown("#### Result")
    
                if run:
                    patient_dict = st.session_state["patient_input"]
                    input_df = pd.DataFrame([patient_dict])
    
                    with st.spinner("Scoring patient via heart_disease_pipeline.pkl..."):
                        res_df = predict(input_df)
    
                    label = int(res_df.loc[0, "prediction_label"])
                    score = float(res_df.loc[0, "prediction_score"])
                    readable = str(res_df.loc[0, "prediction_readable"])
                    css_class = "high" if label == 1 else "low"
    
                    st.markdown(
                        f'<div class="result-label {css_class}">{readable}</div>'
                        f'<div class="result-caption">Model confidence: {score:.0%}</div>',
                        unsafe_allow_html=True,
                    )
    
                    gauge_fig = create_plotly_gauge(
                        score_percent=score * 100,
                        is_high_risk=(label == 1),
                        label=readable,
                    )
                    st.plotly_chart(gauge_fig, use_container_width=True)
    
                    st.markdown(
                        f'<div class="reliability-strip">⚠️ <div><b>Reliability note:</b> '
                        f'{RELIABILITY_NOTE}</div></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("Fill in the patient details and click **Run Screening** to see a result.")
    
    
    # ----------------------------------------------------------------------
    # 2. Batch Prediction Page
    # ----------------------------------------------------------------------
    def render_batch_prediction_page() -> None:
        render_header(
            subtitle="Batch risk screening from an uploaded CSV",
            model_chip="Model: heart_disease_classifier v1 (heart_disease_pipeline.pkl)",
        )
    
        with st.container(border=True):
            st.markdown("#### Upload patient data")
            st.caption(
                "The file must contain these columns: "
                + ", ".join(FEATURE_COLUMNS)
            )
    
            template_csv = generate_csv_template()
            
            col_up1, col_up2 = st.columns([3, 1])
            with col_up1:
                uploaded_file = st.file_uploader(
                    "Upload CSV file",
                    type=["csv"],
                    help="Expected columns: " + ", ".join(FEATURE_COLUMNS),
                )
            with col_up2:
                st.markdown("<br>", unsafe_allow_html=True)
                st.download_button(
                    "📥 Download CSV template",
                    data=template_csv,
                    file_name="cardioscreen_batch_template.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
    
            if st.button("🚀 Load Sample Cohort (8 Patients Demo)", type="secondary"):
                sample_io = io.StringIO(template_csv)
                st.session_state["batch_raw"] = pd.read_csv(sample_io)
            elif uploaded_file is not None:
                try:
                    st.session_state["batch_raw"] = pd.read_csv(uploaded_file)
                except Exception as exc:
                    st.error(f"Could not read this file as CSV: {exc}")
    
        if "batch_raw" not in st.session_state or st.session_state["batch_raw"].empty:
            return
    
        batch_df = st.session_state["batch_raw"]
        problems = validate_columns(batch_df)
        if problems:
            with st.container(border=True):
                st.markdown("#### File validation failed")
                for p in problems:
                    st.error(p)
            return
    
        with st.spinner(f"Scoring {len(batch_df)} patients via heart_disease_pipeline.pkl..."):
            results_df, errs, summary = validate_and_process_batch(batch_df)
    
        with st.container(border=True):
            st.markdown("#### Results")
    
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(
                    f'<div class="stat-block"><div class="value">{summary["total"]}</div>'
                    f'<div class="label">Patients screened</div></div>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f'<div class="stat-block"><div class="value" style="color: {RISK_HIGH};">{summary["high_count"]}</div>'
                    f'<div class="label" style="color: {RISK_HIGH};">Flagged elevated risk</div></div>',
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown(
                    f'<div class="stat-block"><div class="value" style="color: {RISK_LOW};">{summary["low_count"]}</div>'
                    f'<div class="label" style="color: {RISK_LOW};">Flagged low risk</div></div>',
                    unsafe_allow_html=True,
                )
            with c4:
                st.markdown(
                    f'<div class="stat-block"><div class="value">{int(summary["avg_score"] * 100)}%</div>'
                    f'<div class="label">Avg Risk Score</div></div>',
                    unsafe_allow_html=True,
                )
    
            st.markdown("<br>", unsafe_allow_html=True)
    
            col_f1, col_f2 = st.columns([2, 2])
            with col_f1:
                risk_filter = st.radio(
                    "Filter by Risk Category",
                    options=["All", "Elevated Risk (Class 1)", "Low Risk (Class 0)"],
                    horizontal=True,
                )
            with col_f2:
                search_query = st.text_input("🔍 Search Patient ID or attributes...", "")
    
            filtered_df = results_df.copy()
            if risk_filter == "Elevated Risk (Class 1)":
                filtered_df = filtered_df[filtered_df["prediction_label"] == 1]
            elif risk_filter == "Low Risk (Class 0)":
                filtered_df = filtered_df[filtered_df["prediction_label"] == 0]
    
            if search_query:
                filtered_df = filtered_df[
                    filtered_df.astype(str).apply(lambda row: row.str.contains(search_query, case=False).any(), axis=1)
                ]
    
            display_cols = [
                'Patient ID', 'Age', 'Gender', 'Blood Pressure', 'Cholesterol',
                'Glucose', 'Smoking', 'BMI', 'Family History',
                'Predicted Label', 'Confidence (%)', 'Risk Level'
            ]
            st.dataframe(filtered_df[display_cols], use_container_width=True, height=320)
    
            st.download_button(
                "📥 Download results as CSV",
                data=filtered_df[display_cols].to_csv(index=False).encode("utf-8"),
                file_name="cardioscreen_batch_results.csv",
                mime="text/csv",
                type="primary",
            )
    
            st.markdown(
                f'<div class="reliability-strip">⚠️ <div><b>Reliability note:</b> '
                f'{RELIABILITY_NOTE}</div></div>',
                unsafe_allow_html=True,
            )
    
    
    # ----------------------------------------------------------------------
    # Router
    # ----------------------------------------------------------------------
    if page == "Single Prediction":
        render_single_prediction_page()
    elif page == "Batch Prediction":
        render_batch_prediction_page()
    
    