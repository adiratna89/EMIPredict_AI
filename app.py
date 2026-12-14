
import pandas as pd
import streamlit as st

from src.predict import load_models, predict

st.set_page_config(page_title="EMIPredict AI", page_icon="💰", layout="wide")


@st.cache_resource
def get_models():
    return load_models()


preprocessor, classifier, regressor = get_models()

cat_columns = preprocessor.transformers_[1][2]
cat_values = dict(zip(
    cat_columns,
    preprocessor.named_transformers_["cat"].categories_,
))
cat_values = {k: [v for v in vals if k not in ("credit_risk_band", "employment_stability_band", "salary_band")] for k, vals in cat_values.items()}

st.title("EMIPredict AI: Financial Risk Assessment")
st.write("Enter a customer's details to check EMI eligibility and the maximum safe monthly EMI.")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Personal and employment")
    age = st.number_input("Age", 18, 70, 35)
    gender = st.selectbox("Gender", cat_values["gender"])
    marital_status = st.selectbox("Marital status", cat_values["marital_status"])
    education = st.selectbox("Education", cat_values["education"])
    employment_type = st.selectbox("Employment type", cat_values["employment_type"])
    company_type = st.selectbox("Company type", cat_values["company_type"])
    years_of_employment = st.number_input("Years of employment", 0.0, 45.0, 5.0, step=0.5)
    monthly_salary = st.number_input("Monthly salary (INR)", 15000, 200000, 60000, step=1000)

with col2:
    st.subheader("Household and expenses")
    house_type = st.selectbox("House type", cat_values["house_type"])
    monthly_rent = st.number_input("Monthly rent (INR)", 0, 100000, 0, step=500)
    family_size = st.number_input("Family size", 1, 10, 3)
    dependents = st.number_input("Dependents", 0, 8, 1)
    school_fees = st.number_input("School fees (INR)", 0, 100000, 0, step=500)
    college_fees = st.number_input("College fees (INR)", 0, 100000, 0, step=500)
    travel_expenses = st.number_input("Travel expenses (INR)", 0, 50000, 3000, step=500)
    groceries_utilities = st.number_input("Groceries and utilities (INR)", 0, 100000, 10000, step=500)
    other_monthly_expenses = st.number_input("Other expenses (INR)", 0, 100000, 5000, step=500)

with col3:
    st.subheader("Finances and loan request")
    existing_loans = st.selectbox("Existing loans", cat_values["existing_loans"])
    current_emi_amount = st.number_input("Current EMI (INR)", 0, 100000, 0, step=500)
    credit_score = st.number_input("Credit score", 300, 850, 700)
    bank_balance = st.number_input("Bank balance (INR)", 0, 5000000, 100000, step=5000)
    emergency_fund = st.number_input("Emergency fund (INR)", 0, 2000000, 30000, step=5000)
    emi_scenario = st.selectbox("EMI scenario", cat_values["emi_scenario"])
    requested_amount = st.number_input("Requested amount (INR)", 10000, 5000000, 300000, step=10000)
    requested_tenure = st.number_input("Requested tenure (months)", 3, 120, 24)

if st.button("Assess customer", type="primary"):
    raw_inputs = {
        "age": age, "gender": gender, "marital_status": marital_status,
        "education": education, "monthly_salary": monthly_salary,
        "employment_type": employment_type, "years_of_employment": years_of_employment,
        "company_type": company_type, "house_type": house_type,
        "monthly_rent": monthly_rent, "family_size": family_size,
        "dependents": dependents, "school_fees": school_fees,
        "college_fees": college_fees, "travel_expenses": travel_expenses,
        "groceries_utilities": groceries_utilities,
        "other_monthly_expenses": other_monthly_expenses,
        "existing_loans": existing_loans, "current_emi_amount": current_emi_amount,
        "credit_score": credit_score, "bank_balance": bank_balance,
        "emergency_fund": emergency_fund, "emi_scenario": emi_scenario,
        "requested_amount": requested_amount, "requested_tenure": requested_tenure,
    }

    result = predict(raw_inputs, preprocessor, classifier, regressor)

    left, right = st.columns(2)
    left.metric("EMI eligibility", result["label"])
    right.metric("Maximum safe monthly EMI", f"INR {result['max_emi']:,.0f}")

    st.subheader("Class probabilities")
    prob_df = pd.DataFrame(
        {"Probability": result["probabilities"]}
    )
    st.bar_chart(prob_df)
