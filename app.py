import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("loan_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Loan Prediction", page_icon="🏦")

st.title("🏦 Loan Approval Prediction")
st.write("Fill in the customer's details below.")

# ---------- User Inputs ----------
age = st.number_input("Age", 18, 70, 30)

income = st.number_input(
    "Annual Income",
    min_value=0.0,
    value=50000.0
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=0.0,
    value=15000.0
)

credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=850,
    value=700
)

experience = st.number_input(
    "Years of Experience",
    min_value=0,
    max_value=40,
    value=5
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

education = st.selectbox(
    "Education",
    [
        "Bachelors",
        "Masters",
        "PhD",
        "High School"
    ]
)

city = st.selectbox(
    "City",
    [
        "Chicago",
        "Houston",
        "New York",
        "San Francisco"
    ]
)

employment = st.selectbox(
    "Employment Type",
    [
        "Salaried",
        "Self-Employed",
        "Unemployed"
    ]
)

# ---------- Prediction ----------

if st.button("Predict Loan Approval"):

    gender = 1 if gender == "Male" else 0

    data = pd.DataFrame({
        "Age":[age],
        "Income":[income],
        "LoanAmount":[loan_amount],
        "CreditScore":[credit_score],
        "YearsExperience":[experience],
        "Gender":[gender],

        "Education_High School":[1 if education=="High School" else 0],
        "Education_Masters":[1 if education=="Masters" else 0],
        "Education_PhD":[1 if education=="PhD" else 0],

        "City_Houston":[1 if city=="Houston" else 0],
        "City_New York":[1 if city=="New York" else 0],
        "City_San Francisco":[1 if city=="San Francisco" else 0],

        "EmploymentType_Self-Employed":[
            1 if employment=="Self-Employed" else 0
        ],
        "EmploymentType_Unemployed":[
            1 if employment=="Unemployed" else 0
        ]
    })

    numeric_cols = [
        "Age",
        "Income",
        "LoanAmount",
        "CreditScore",
        "YearsExperience"
    ]

    data[numeric_cols] = scaler.transform(data[numeric_cols])

    prediction = model.predict(data)

    probability = model.predict_proba(data)[0][1]

    if prediction[0] == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    st.write(f"Approval Probability: **{probability:.2%}**")