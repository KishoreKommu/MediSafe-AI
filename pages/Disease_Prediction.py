import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter
import tempfile

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="MediSafe AI Assistant",
    page_icon="🩺",
    layout="wide"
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
# Premium Hero Header Section
# -----------------------------
st.title("🩺 MediSafe AI Health Assistant")
st.markdown(
    "An advanced diagnostic support interface combining Machine Learning classifications, "
    "pharmaceutical indicators, and contraindication validation protocols."
)
st.markdown("---")

# -----------------------------
# Data & Model Loaders
# -----------------------------
@st.cache_resource
def load_disease_model():
    model = joblib.load("models/disease_model.pkl")
    return model

model = load_disease_model()

@st.cache_data
def load_symptoms():
    data = pd.read_csv("C:/Users/KISHORE/OneDrive/Documents/projects/ml/Medisafe/data/disease/Training.csv")
    symptom_list = data.drop("prognosis", axis=1).columns.tolist()
    return symptom_list

symptoms = load_symptoms()

# -----------------------------
# Patient Information Card
# -----------------------------
st.subheader("👤 Patient Intake Information")

with st.container(border=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        patient_name = st.text_input("Patient Name", placeholder="Enter full name")
    with col2:
        age = st.number_input("Age", min_value=1, max_value=120, value=25)
    with col3:
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])

    col4, col5, col6 = st.columns(3)
    with col4:
        weight = st.number_input("Weight (kg)", min_value=1, max_value=200, value=60)
    with col5:
        height = st.number_input("Height (cm)", min_value=50, max_value=250, value=170)
    with col6:
        blood_group = st.selectbox("Blood Group", ["A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"])

st.markdown("---")

# -----------------------------
# Symptom Selection & Engine
# -----------------------------
st.subheader("🩺 Diagnostic Symptom Selection")

with st.container(border=True):
    selected_symptoms = st.multiselect(
        "Select observed patient symptoms from the standardized diagnostic list:",
        symptoms,
        placeholder="Choose symptoms..."
    )

def prepare_input(selected):
    input_values = []
    for symptom in symptoms:
        if symptom in selected:
            input_values.append(1)
        else:
            input_values.append(0)
    dataframe = pd.DataFrame([input_values], columns=symptoms)
    return dataframe

def predict_disease(selected):
    input_data = prepare_input(selected)
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)
    confidence = np.max(probability) * 100
    return prediction, confidence, probability

predict_button = st.button("🔍 Analyze Symptoms & Process Inference", use_container_width=True, type="primary")

if predict_button:
    if len(selected_symptoms) == 0:
        st.warning("⚠️ Action Required: Please select at least one clinical symptom to process model inference.")
    else:
        disease, confidence, probability = predict_disease(selected_symptoms)
        st.session_state["disease"] = disease
        st.session_state["confidence"] = confidence

        st.markdown("---")
        st.subheader("📊 Diagnostic Model Outputs")
        
        graph_col, card_col = st.columns([3, 2])
        
        with card_col:
            with st.container(border=True):
                st.markdown("### 📋 Primary Hypothesis")
                st.markdown(f"**Inferred Prognosis:** `{disease}`")
                st.markdown(f"**Classification Confidence:** `{confidence:.2f}%`")
                
                if confidence > 75:
                    st.success("🟢 High Statistical Confidence Match")
                elif confidence > 40:
                    st.warning("🟡 Moderate Statistical Confidence Match")
                else:
                    st.error("🔴 Low Statistical Confidence - Further Assessment Required")
        
        with graph_col:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=confidence,
                title={"text": "Prediction Confidence Metric (%)", "font": {"size": 16}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#1f77b4"},
                    "steps": [
                        {"range": [0, 40], "color": "#f8d7da"},
                        {"range": [40, 75], "color": "#fff3cd"},
                        {"range": [75, 100], "color": "#d1e7dd"}
                    ]
                }
            ))
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Session Status Check
# -----------------------------
if "disease" in st.session_state:
    st.info(f"🧬 Active Diagnostic Target in State: **{st.session_state['disease']}**")

# -----------------------------
# Data Core: Pharmaceutical Reviews
# -----------------------------
@st.cache_data
def load_drug_reviews():
    path = "C:/Users/KISHORE/OneDrive/Documents/projects/ml/Medisafe/data/interactions/drugsComTrain_raw.csv"
    reviews = pd.read_csv(path)
    reviews["drugName"] = reviews["drugName"].astype(str).str.lower().str.strip()
    reviews["condition"] = reviews["condition"].astype(str).str.lower().str.strip()
    return reviews

drug_reviews = load_drug_reviews()

def calculate_medicine_score(data):
    ranking = data.groupby("drugName").agg(
        average_rating=("rating", "mean"),
        total_reviews=("drugName", "count"),
        useful_count=("usefulCount", "mean")
    ).reset_index()

    ranking["rating_score"] = ranking["average_rating"] / 10

    max_useful = ranking["useful_count"].max()
    if max_useful == 0:
        max_useful = 1
    ranking["useful_score"] = ranking["useful_count"] / max_useful

    max_reviews = ranking["total_reviews"].max()
    if max_reviews == 0:
        max_reviews = 1
    ranking["review_score"] = ranking["total_reviews"] / max_reviews

    ranking["AI Score"] = (0.5 * ranking["rating_score"] + 
                           0.3 * ranking["useful_score"] + 
                           0.2 * ranking["review_score"])

    ranking = ranking.sort_values(by="AI Score", ascending=False)
    return ranking

def recommend_medicines(disease):
    disease = disease.lower()
    filtered = drug_reviews[drug_reviews["condition"].str.contains(disease, na=False)]
    
    if filtered.empty:
        words = disease.split()
        for word in words:
            filtered = drug_reviews[drug_reviews["condition"].str.contains(word, na=False)]
            if not filtered.empty:
                break

    if filtered.empty:
        return pd.DataFrame()

    result = calculate_medicine_score(filtered)
    return result.head(5)

# -----------------------------
# Medicine Recommendations Display
# -----------------------------
if "disease" in st.session_state:
    predicted_disease = st.session_state["disease"]
    st.markdown("---")
    st.subheader("💊 AI Therapeutics & Pharmaceutical Recommendations")
    st.markdown("Cross-weighted recommendations optimized by *Average Clinical Rating*, *Patient Efficacy Feedback*, and *Data Volume*.")

    recommendations = recommend_medicines(predicted_disease)

    if recommendations.empty:
        st.warning("⚠️ No historical pharmaceutical recommendations mapped for this classified condition inside the database.")
    else:
        # Save to session state for PDF compiling
        st.session_state["recommended_medicines"] = (
            recommendations["drugName"].head(5).str.title().tolist()
        )

        grid_cols = st.columns(len(recommendations))
        for idx, (index, row) in enumerate(recommendations.iterrows()):
            medicine_name = row["drugName"].title()
            score = row["AI Score"] * 100
            
            with grid_cols[idx]:
                with st.container(border=True):
                    st.markdown(f"#### 💊 {medicine_name}")
                    st.metric(label="AI Suitability Score", value=f"{score:.1f}%")
                    st.markdown(f"⭐ **Avg Rating:** {row['average_rating']:.1f}/10")
                    st.markdown(f"👥 **Total Reviews:** {int(row['total_reviews'])}")
                    st.markdown(f"👍 **Usefulness Metric:** {row['useful_count']:.0f}")

        # Plotly chart optimization
        chart_data = recommendations.copy()
        chart_data["Medicine"] = chart_data["drugName"].str.title()
        
        fig = go.Figure()
        fig.add_bar(
            x=chart_data["Medicine"],
            y=chart_data["AI Score"] * 100,
            text=(chart_data["AI Score"] * 100).round(2),
            textposition='auto',
            marker_color='#2ca02c'
        )
        fig.update_layout(
            title="Comparative Suitability Index Matrix",
            xaxis_title="Pharmaceutical Agent",
            yaxis_title="AI Suitability Score (%)",
            height=350,
            margin=dict(t=50, b=30, l=40, r=40)
        )
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Secondary Database Integration: Side Effects
# -----------------------------
@st.cache_data
def load_medicine_details():
    path = "C:/Users/KISHORE/OneDrive/Documents/projects/ml/Medisafe/data/side_effects/Medicine_Details.csv"
    medicine = pd.read_csv(path)
    medicine["Medicine Name"] = medicine["Medicine Name"].astype(str).str.lower().str.strip()
    return medicine

medicine_details = load_medicine_details()

def get_medicine_details(name):
    name = name.lower().strip()
    result = medicine_details[medicine_details["Medicine Name"].str.contains(name, na=False)]
    return result

def clean_side_effects(text):
    if pd.isna(text):
        return ["Information not available"]
    text = str(text)
    effects = text.replace("; ", ",").split(",")
    cleaned = [effect.strip() for effect in effects if effect.strip()]
    return cleaned

# -----------------------------
# Detailed Recommendation Discovery View
# -----------------------------
if "disease" in st.session_state and not recommendations.empty:
    st.markdown("---")
    st.subheader("📖 Advanced Substance Profiling & Safety Contraindications")
    
    selected_medicine = st.selectbox(
        "Choose an agent to inspect detailed chemical configurations:",
        recommendations["drugName"].str.title().tolist()
    )

    selected_details = get_medicine_details(selected_medicine)

    if selected_details.empty:
        st.warning("📋 Metadata structural configurations are missing for this specific agent in the references database.")
    else:
        medicine_row = selected_details.iloc[0]
        
        with st.container(border=True):
            st.markdown(f"### Chemical Agent: **{selected_medicine}**")
            
            m_col1, m_col2, m_col3 = st.columns(3)
            with m_col1:
                st.metric("Registered Manufacturer", medicine_row.get("Manufacturer", "N/A"))
            with m_col2:
                st.metric("Patient Satisfaction Index", f"{medicine_row.get('Average Review %', 'N/A')}")
            with m_col3:
                st.metric("Excellent Grading Ratio", f"{medicine_row.get('Excellent Review %', 'N/A')}")
                
            st.markdown("#### 🧪 Composition Matrix")
            st.info(medicine_row.get("Composition", "Not available"))
            
            st.markdown("#### 🩹 Confirmed Clinical Uses")
            st.write(medicine_row.get("Uses", "Not available"))
            
            st.markdown("#### ⚠️ Warned Side Effects & Adverse Events")
            side_effect_list = clean_side_effects(medicine_row.get("Side_effects", ""))
            
            # Display side effects as stylized inline badge chips instead of messy long lines
            effects_html = "".join([f"<span style='background-color:#fff3cd; color:#856404; padding:4px 10px; margin:4px; border-radius:4px; display:inline-block; font-weight:500;'>⚠️ {fx}</span>" for fx in side_effect_list])
            st.markdown(effects_html, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            
            image_url = medicine_row.get("Image URL", None)
            if isinstance(image_url, str) and image_url.startswith("http"):
                st.image(image_url, caption=f"Database reference image for {selected_medicine}", width=250)

# -----------------------------
# Isolated Medicine Query Terminal
# -----------------------------
st.markdown("---")
st.subheader("🔎 Direct Knowledge Base Terminal Query")

with st.container(border=True):
    search_name = st.text_input("Enter exact or partial medicine name for ad-hoc search:")
    search_triggered = st.button("Query Database Information File")

if search_triggered:
    if search_name:
        result = get_medicine_details(search_name)
        if result.empty:
            st.error("❌ Search Entity Error: The requested medicine could not be cross-referenced within current data logs.")
        else:
            for _, row in result.iterrows():
                with st.container(border=True):
                    st.markdown(f"### 💊 Chemical Profile: {row['Medicine Name'].title()}")
                    st.markdown(f"**Molecular Composition:** {row['Composition']}")
                    st.markdown(f"**Indicated Therapeutic Uses:** {row['Uses']}")
                    st.markdown(f"**Documented Adverse Actions:** {row['Side_effects']}")
    else:
        st.warning("Please supply an agent lookup string before running the database query engine.")

# -----------------------------
# PDF Structuring & Report Engine
# -----------------------------
def create_pdf_report():
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    path = temp_file.name
    document = SimpleDocTemplate(path, pagesize=letter)
    styles = getSampleStyleSheet()
    content = []

    content.append(Paragraph("MediSafe AI Health Report", styles["Title"]))
    content.append(Spacer(1, 20))

    patient_data = [
        ["Patient Name", patient_name if patient_name else "Guest"],
        ["Age", str(age)],
        ["Gender", gender],
        ["Weight", str(weight) + " kg"],
        ["Blood Group", blood_group]
    ]

    table = Table(patient_data)
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 1, None),
        ("BACKGROUND", (0, 0), (0, -1), None),
        ("PADDING", (0, 0), (-1, -1), 6)
    ]))

    content.append(Paragraph("Patient Details", styles["Heading2"]))
    content.append(table)
    content.append(Spacer(1, 20))

    if "disease" in st.session_state:
        content.append(Paragraph("Disease Prediction Inference", styles["Heading2"]))
        content.append(Paragraph(
            f"<b>Predicted Condition Target:</b> {st.session_state['disease']}<br/>"
            f"<b>Model Classification Confidence:</b> {st.session_state['confidence']:.2f}%", 
            styles["Normal"]
        ))
        content.append(Spacer(1, 20))

    if "recommended_medicines" in st.session_state:
        content.append(Paragraph("Recommended Formulations Matrix", styles["Heading2"]))
        medicines = st.session_state["recommended_medicines"]
        for medicine in medicines:
            content.append(Paragraph(f"• {medicine}", styles["Normal"]))

    if "interaction" in st.session_state:
        content.append(Spacer(1, 20))
        content.append(Paragraph("Drug Interaction Screening Analysis", styles["Heading2"]))
        content.append(Paragraph(str(st.session_state["interaction"]), styles["Normal"]))

    document.build(content)
    return path

# -----------------------------
# Automated Document Generator & Wrap up
# -----------------------------
st.markdown("---")
st.subheader("📄 Automated Patient Consultation Report Summary")

with st.container(border=True):
    r_col1, r_col2, r_col3 = st.columns(3)
    with r_col1:
        st.metric("Target Subject Identification", patient_name if patient_name else "Guest")
    with r_col2:
        st.metric("Primary Prognosis Vector", st.session_state.get("disease", "Awaiting Inferences"))
    with r_col3:
        conf_val = st.session_state.get("confidence", None)
        st.metric("Inference Score Probability", f"{conf_val:.2f}%" if conf_val is not None else "0.00%")

    if "recommended_medicines" in st.session_state:
        st.markdown("##### 📋 Extracted Prescriptive Treatment Candidates")
        for med in st.session_state["recommended_medicines"]:
            st.success(f"Formulation Option Indexed: **{med}**")

    if "interaction" in st.session_state:
        st.markdown("##### ⚠️ Screened Clinical Risk Interaction Matrices")
        st.write(st.session_state["interaction"])

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("📄 Generate & Build Finalized Clinical Health Summary Report", use_container_width=True):
        pdf_path = create_pdf_report()
        with open(pdf_path, "rb") as file:
            st.download_button(
                label="⬇️ Download Full Exported MediSafe Digital Diagnostic Report (PDF)",
                data=file,
                file_name="MediSafe_AI_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

# -----------------------------
# Standardized Application Footer
# -----------------------------
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    "<div style='text-align: center; color: gray; font-size: 0.9em; border-top: 1px solid #ddd; padding-top: 20px;'>"
    "<strong>MediSafe AI Suite</strong><br>"
    "Artificial Intelligence Clinical Decision Support Verification Platform Prototypes.<br>"
    "<em>System Intended Strictly for Educational Performance Tracking and Analysis. Not a Direct Clinical Substitute.</em>"
    "</div>", 
    unsafe_allow_html=True
)