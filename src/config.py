
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"
CLASSIFIER_PATH = MODEL_DIR / "best_classification_model.json"
REGRESSOR_PATH = MODEL_DIR / "best_regression_model.json"

LABELS = {0: "Not Eligible", 1: "High Risk", 2: "Eligible"}

CREDIT_BINS = [299, 579, 669, 739, 799, 850]
CREDIT_LABELS = ["Poor", "Fair", "Good", "Very Good", "Excellent"]

EMPLOYMENT_BINS = [-1, 1, 3, 7, 15, 100]
EMPLOYMENT_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]

SALARY_BINS = [0, 30000, 60000, 90000, 120000, 150000, 200000]
SALARY_LABELS = ["15K-30K", "30K-60K", "60K-90K", "90K-120K", "120K-150K", "150K-200K"]

INTEREST_FACTOR = 0.12
