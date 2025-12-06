# Medical Insurance Cost Prediction using Linear Regression

## 🚀 Live Demo
👉 Try the app here: **https://your-streamlit-link.streamlit.app**

## 📌 Project Overview
This project predicts medical insurance costs based on personal and lifestyle factors using Linear Regression. The model is trained using a real-world medical insurance dataset and deployed as an interactive web application.

## 🧠 Problem Statement
Medical insurance costs vary significantly based on age, BMI, smoking habits, and other demographic factors. This project aims to build a machine learning model that accurately predicts insurance charges using regression techniques.

## 📊 Dataset Features
- age
- sex
- bmi
- children
- smoker
- region
- charges (target)

## 🔍 Exploratory Data Analysis (EDA)
Key insights:
- Medical charges are right-skewed.
- Smokers incur significantly higher costs.
- Age and BMI have strong positive correlation with charges.
- Gender and region have minimal impact.

## 🏗️ Model Building
- Linear Regression
- Ridge Regression
- Lasso Regression

### ✅ Final Model Selected:
**Linear Regression** due to best interpretability and similar performance across all models.

### 📈 Model Performance:
- RMSE: ~5796
- R² Score: ~0.78

## 🚀 Deployment
The model is deployed using **Streamlit** and can predict real-time insurance cost based on user inputs.

## 🛠️ Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit
- Joblib

## ▶️ How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
