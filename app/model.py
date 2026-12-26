from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "credit_model.joblib"


def load_model() -> dict:
    """Charge le .joblib : {"model", "threshold", "labels", "feature_columns"}."""
    return joblib.load(MODEL_PATH)


def predict(bundle: dict, features: dict) -> dict:
    """Prédit le risque de défaut pour un emprunteur.

    `features` contient les 10 champs saisis par le client ; « loan_percent_income »
    est calculé ici (montant du prêt / revenu annuel), comme dans le jeu de données.
    """
    model = bundle["model"]
    threshold = bundle["threshold"]
    labels = bundle["labels"]

    row = dict(features)
    row["loan_percent_income"] = round(row["loan_amount"] / row["annual_income"], 2)

    # Mêmes colonnes, dans le même ordre qu'à l'entraînement
    df = pd.DataFrame([row])[bundle["feature_columns"]]

    p_default = float(model.predict_proba(df)[0][1])
    class_id = int(p_default >= threshold)
    return {
        "class_id": class_id,
        "class_name": labels[class_id],
        "default_probability": p_default,
        "threshold": float(threshold),
        "probabilities": {labels[0]: 1.0 - p_default, labels[1]: p_default},
    }
