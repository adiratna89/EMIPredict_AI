
import pandas as pd
from src.config import (
    CREDIT_BINS, CREDIT_LABELS,
    EMPLOYMENT_BINS, EMPLOYMENT_LABELS,
    SALARY_BINS, SALARY_LABELS,
    INTEREST_FACTOR,
)


def add_totals(d):
    d["total_monthly_expenses"] = (
        d["monthly_rent"] + d["school_fees"] + d["college_fees"]
        + d["travel_expenses"] + d["groceries_utilities"]
        + d["other_monthly_expenses"]
    )
    d["total_obligations"] = d["total_monthly_expenses"] + d["current_emi_amount"]
    return d


def add_ratios(d):
    salary = d["monthly_salary"]
    d["debt_to_income"] = d["current_emi_amount"] / salary
    d["expense_to_income"] = d["total_monthly_expenses"] / salary
    d["obligation_to_income"] = d["total_obligations"] / salary
    d["savings_ratio"] = d["bank_balance"] / salary

    expenses = d["total_monthly_expenses"]
    d["emergency_coverage_months"] = d["emergency_fund"] / expenses if expenses > 0 else 0

    d["requested_emi_estimate"] = (
        d["requested_amount"] / d["requested_tenure"] * (1 + INTEREST_FACTOR)
    )
    d["requested_emi_to_salary"] = d["requested_emi_estimate"] / salary
    d["existing_emi_to_salary"] = d["current_emi_amount"] / salary
    d["financial_pressure_score"] = d["obligation_to_income"] + d["requested_emi_to_salary"]
    d["employment_stability_score"] = (
        d["years_of_employment"] / (d["years_of_employment"] + 1)
    )
    return d


def add_bands(d):
    d["credit_risk_band"] = pd.cut(
        [d["credit_score"]], bins=CREDIT_BINS, labels=CREDIT_LABELS
    )[0]
    d["employment_stability_band"] = pd.cut(
        [d["years_of_employment"]], bins=EMPLOYMENT_BINS, labels=EMPLOYMENT_LABELS
    )[0]
    d["salary_band"] = pd.cut(
        [d["monthly_salary"]], bins=SALARY_BINS, labels=SALARY_LABELS
    )[0]
    return d


def build_features(raw_inputs, preprocessor):
    d = dict(raw_inputs)
    d = add_totals(d)
    d = add_ratios(d)
    d = add_bands(d)
    df = pd.DataFrame([d])
    return df[list(preprocessor.feature_names_in_)]
