import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load trained model and scaler
model = joblib.load("models/linear_regression_model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.set_page_config(page_title="Medical Insurance Cost Predictor", layout="centered")

st.title("💊 Medical Insurance Cost Prediction")
st.write("Enter patient details to predict medical insurance charges.")

# User input
age = st.slider("Age", 18, 100, 30)
bmi = st.slider("BMI", 10.0, 50.0, 25.0)
children = st.slider("Number of Children", 0, 5, 1)
sex = st.selectbox("Sex", ["male", "female"])
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox("Region", ["northwest", "northeast", "southeast", "southwest"])

# Encode inputs
sex_male = 1 if sex == "male" else 0
smoker_yes = 1 if smoker == "yes" else 0

region_northwest = 1 if region == "northwest" else 0
region_southeast = 1 if region == "southeast" else 0
region_southwest = 1 if region == "southwest" else 0

input_data = pd.DataFrame([[age, bmi, children,
                            sex_male, smoker_yes,
                            region_northwest, region_southeast, region_southwest]],
                          columns=[
                              "age", "bmi", "children",
                              "sex_male", "smoker_yes",
                              "region_northwest", "region_southeast", "region_southwest"
                          ])

# Scale input
input_scaled = scaler.transform(input_data)

# Prediction
if st.button("Predict Insurance Cost"):
    prediction = model.predict(input_scaled)
    st.success(f"💰 Estimated Medical Insurance Cost: ${round(prediction[0], 2)}")
