
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="centered"
)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "diabetes_prediction_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Application heading
st.title("🩺 Diabetes Prediction System")
st.write("Machine Learning Based Prediction Application")

st.divider()

st.subheader("Enter Patient Information")

# Patient inputs
age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

bmi = st.number_input(
    "BMI",
    min_value=5.0,
    max_value=80.0,
    value=25.0
)

systolic_bp = st.number_input(
    "Systolic Blood Pressure",
    min_value=50.0,
    max_value=300.0,
    value=120.0
)

diastolic_bp = st.number_input(
    "Diastolic Blood Pressure",
    min_value=20.0,
    max_value=200.0,
    value=80.0
)

hba1c = st.number_input(
    "HbA1c Level",
    min_value=2.0,
    max_value=25.0,
    value=5.5
)

# Prediction button

if st.button("Predict", type="primary", key="predict_button"):

    input_data = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "BMI": bmi,
        "Systolic_BP": systolic_bp,
        "Diastolic_BP": diastolic_bp,
        "HbA1c_Level": hba1c
    }])

    # Generate prediction
    prediction = model.predict(input_data)[0]

    # Generate probabilities
    probabilities = model.predict_proba(input_data)[0]

    st.divider()
    st.subheader("Prediction Result")

    st.success(f"Predicted Class: {prediction}")

    st.write("Model class probabilities:")

    for class_label, probability in zip(
        model.classes_, probabilities
    ):
        st.write(
            f"Class {class_label}: {probability * 100:.2f}%"
        )

    # Uncertainty warning
    sorted_probs = sorted(probabilities, reverse=True)

    if sorted_probs[0] < 0.60 or (
        sorted_probs[0] - sorted_probs[1] < 0.10
    ):
        st.warning(
            "The model prediction is uncertain. "
            "Multiple classes have similar probabilities."
        )

st.divider()

st.caption(
    "Educational project only. This prediction is not a medical "
    "diagnosis and should not guide treatment decisions."
)
