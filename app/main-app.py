import streamlit as st
from streamlit_option_menu import option_menu

# Import the render functions directly from your files
import al_app as cardioscreen_app
import cy_app as mental_health_app
import iz_app as salary_predictor_app


# 1. Global Page Configuration (Must be first)
st.set_page_config(
    page_title="MLOps Suite • Multi-Tool Platform",
    page_icon="🖥️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# 2. Chrome-style Tab Navigation Bar
selected_tab = option_menu(
    menu_title=None,
    options=["🫀 CardioScreen", "🧠 Mental Health Predictor", "💼 AI Salary Predictor"],
    icons=["heart-pulse", "brain", "cash-stack"],
    default_index=0,
    orientation="horizontal",
    styles={
        "container": {"padding": "0!important", "background-color": "#0f172a"},
        "icon": {"color": "#38bdf8", "font-size": "16px"},
        "nav-link": {
            "font-size": "14px",
            "text-align": "center",
            "margin": "0px 2px",
            "border-radius": "8px 8px 0px 0px",
            "background-color": "#1e293b",
            "color": "#94a3b8",
        },
        "nav-link-selected": {"background-color": "#334155", "color": "#ffffff", "border-top": "3px solid #38bdf8"},
    },
)

# 3. Router logic calling the functions
if selected_tab == "🫀 CardioScreen":
    cardioscreen_app.render()
elif selected_tab == "🧠 Mental Health Predictor":
    mental_health_app.render()
elif selected_tab == "💼 AI Salary Predictor":
    salary_predictor_app.render()