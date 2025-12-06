import numpy as np
import pandas as pd
import joblib

# Load trained model and scaler
model = joblib.load("models/linear_regression_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Example input (you can change these values)
sample_input = {
    "age": 40,
    "bmi": 28.5,
    "children": 2,
    "sex_male": 1,          # male = 1, female = 0
    "smoker_yes": 0,        # yes = 1, no = 0
    "region_northwest": 0,
    "region_southeast": 0,
    "region_southwest": 1
}

# Convert to DataFrame
input_df = pd.DataFrame([sample_input])

# Scale the input
input_scaled = scaler.transform(input_df)

# Prediction
prediction = model.predict(input_scaled)

print("Predicted Medical Insurance Cost: $", round(prediction[0], 2))
