
import joblib
import numpy as np
from xgboost import XGBClassifier, XGBRegressor

from src.config import (
    PREPROCESSOR_PATH, CLASSIFIER_PATH, REGRESSOR_PATH, LABELS
)
from src.features import build_features


def load_models():
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    classifier = XGBClassifier()
    classifier.load_model(str(CLASSIFIER_PATH))

    regressor = XGBRegressor()
    regressor.load_model(str(REGRESSOR_PATH))

    return preprocessor, classifier, regressor

def predict(raw_inputs, preprocessor, classifier, regressor):
    features = build_features(raw_inputs, preprocessor)
    processed = preprocessor.transform(features)

    probabilities = classifier.predict_proba(processed)[0]
    class_index = int(np.argmax(probabilities))
    max_emi = float(regressor.predict(processed)[0])

    return {
        "label": LABELS[class_index],
        "probabilities": {LABELS[i]: float(p) for i, p in enumerate(probabilities)},
        "max_emi": max_emi,
    }
