import streamlit as st
from PIL import Image
import os

# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="MediSafe AI",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# CSS Loader
# -----------------------------

css_path = "assets/style.css"

if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# -----------------------------
# Sidebar Navigation & Branding
# -----------------------------

with st.sidebar:
    st.title("💊 MediSafe AI")
    st.caption("Clinical Decision Support System")
    st.markdown("---")
    
    
    st.markdown("---")
    
    theme = st.selectbox(
        "Interface Theme",
        ["Light", "Dark"]
    )
    
    st.markdown("---")
    st.info("💡 Designed for educational and decision support use cases.")

# -----------------------------
# Dashboard Page
# -----------------------------

if page == "🏠 Dashboard":

    # Hero Header Section
    st.title("Welcome to MediSafe AI")
    st.markdown(
        "An intelligent framework combining **Machine Learning**, **Natural Language Processing**, "
        "and **Clinical Informatics** to support diagnostic insights and pharmaceutical analysis."
    )
    
    st.markdown("---")

    # Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(label="Supported Diseases", value="41", delta="Standardized")
    with m2:
        st.metric(label="Medicine Database", value="400+", delta="Indexed")
    with m3:
        st.metric(label="Validated Reviews", value="161K+", delta="NLP Trained")
    with m4:
        st.metric(label="Active ML Models", value="3 Models", delta="Ensemble")

    st.markdown("---")

    # Split Information Area
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("System Overview")
        with st.container(border=True):
            st.markdown(
                """
                MediSafe AI integrates diagnostic analysis and chemical information retrieval into a single, cohesive workflow.
                The framework targets multi-point data validation to assist with:
                
                *   **Symptom-to-Disease mapping** using random forest processing.
                *   **Sentiment trend identification** via historical user and clinical reviews.
                *   **Safety validation** through cross-interaction modeling layers.
                """
            )
            st.warning(
                "⚠️ **Clinical Disclaimer:** This application acts strictly as an educational decision-support architecture. "
                "It does not replace professional medical evaluations, diagnoses, or prescriptions."
            )

    with col_right:
        st.subheader("Core Capabilities")
        with st.container(border=True):
            st.markdown("- **✔️ Diagnostic Inference**")
            st.markdown("- **✔️ Pharmaceutical Suggestions**")
            st.markdown("- **✔️ Side Effect Profiles**")
            st.markdown("- **✔️ Interaction Spotting**")
            st.markdown("- **✔️ Patient Sentiment Trends**")
            st.markdown("- **✔️ Chemical Family Profiling**")

    st.markdown("---")

    # Actionable Quick Access Cards
    st.subheader("Quick Access Modules")
    
    qa_col1, qa_col2, qa_col3 = st.columns(3)
    
    with qa_col1:
        with st.container(border=True):
            st.markdown("### 🩺 Disease Engine")
            st.caption("Map symptom complexes to clinical profiles.")
            
    with qa_col2:
        with st.container(border=True):
            st.markdown("### 💊 Therapeutics")
            st.caption("Review conditional recommendation matrices.")
            
    with qa_col3:
        with st.container(border=True):
            st.markdown("### ⚠ Contraindications")
            st.caption("Check for potential drug-to-drug interactions.")

# -----------------------------
# Placeholder Pages
# -----------------------------

elif page == "🩺 Disease Prediction":
    st.title("🩺 Disease Prediction")
    st.markdown("---")
    st.info("Analytical Sandbox: The Random Forest Disease Prediction engine will run within this workspace view.")

elif page == "💊 Drug Recommendation":
    st.title("💊 Drug Recommendation")
    st.markdown("---")
    st.info("Therapeutic Mapping: Recommendations based on inferred disease vectors will populate here.")

elif page == "📖 Medicine Information":
    st.title("📖 Medicine Information")
    st.markdown("---")
    st.info("Knowledge Base: Search profiles covering chemical compositions, manufacturing sources, and indications.")

elif page == "⚠ Drug Interaction":
    st.title("⚠ Drug Interaction")
    st.markdown("---")
    st.info("Safety Check: Input multiple agents to evaluate cross-reactive risk metrics.")

elif page == "😊 Review Analyzer":
    st.title("😊 Review Sentiment Analysis")
    st.markdown("---")
    st.info("NLP Pipeline: High-dimensional Logistic Regression processing for sentiment distributions.")

elif page == "🧠 Drug Classification":
    st.title("🧠 Drug Classification")
    st.markdown("---")
    st.info("Taxonomy Model: Decision Tree categorization of pharmaceutical families.")

elif page == "📊 Analytics":
    st.title("📊 Analytics Dashboard")
    st.markdown("---")
    st.info("Data Visualization: Population health insights, training metrics, and dataset distributions.")

elif page == "📄 Final Report":
    st.title("📄 Final AI Report")
    st.markdown("---")
    st.info("Report Generator: Compile session discoveries into a structured, clean PDF/Print out summary.")