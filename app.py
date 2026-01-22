import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("model/breast_cancer_svm_model.pkl")
scaler = joblib.load("model/scaler.pkl")

st.title("🧬 Breast Cancer Prediction System")
st.write("Support Vector Machine (SVM) Model")

# User input fields
mean_radius = st.number_input("Mean Radius", min_value=0.0)
mean_texture = st.number_input("Mean Texture", min_value=0.0)
mean_perimeter = st.number_input("Mean Perimeter", min_value=0.0)
mean_area = st.number_input("Mean Area", min_value=0.0)
mean_smoothness = st.number_input("Mean Smoothness", min_value=0.0)
mean_concavity = st.number_input("Mean Concavity", min_value=0.0)

if st.button("Predict"):
    input_data = np.array([
        mean_radius,
        mean_texture,
        mean_perimeter,
        mean_area,
        mean_smoothness,
        mean_concavity
    ]).reshape(1, -1)

    # Scale input
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    if prediction == 0:
        st.error("🔴 Malignant (Cancer Detected)")
    else:
        st.success("🟢 Benign (No Cancer Detected)")
