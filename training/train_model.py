from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "data.csv"
MODEL_PATH = ROOT / "models" / "credit_model.joblib"

# Noms de colonnes du CSV -> noms simples (ce sont ceux que l'API utilisera)
RENAME = {
    "Age": "age",
    "Annual Income": "annual_income",
    "Home Ownership": "home_ownership",
    "Employment Length (Years)": "employment_length",
    "Loan Purpose": "loan_purpose",
    "Loan Grade": "loan_grade",
    "Loan Amount": "loan_amount",
    "Interest Rate": "interest_rate",
    "Default Status": "default_status",
    "Loan % of Income": "loan_percent_income",
    "Previous Default": "previous_default",
    "Credit History Length (Years)": "credit_history_length",
}

# 1. Variables NUMÉRIQUES (pas de StandardScaler : les arbres n'en ont pas besoin)
NUM_COLS = [
    "age",
    "annual_income",
    "employment_length",
    "loan_amount",
    "interest_rate",
    "loan_percent_income",
    "credit_history_length",
]

# 2. Variables ORDINALES : ordre écrit explicitement (du plus faible au plus fort risque)
ORDINAL = {
    "loan_grade": ["A", "B", "C", "D", "E", "F", "G"],
    "previous_default": ["No", "Yes"],
}
ORD_COLS = list(ORDINAL)

# 3. Variables NOMINALES : One-Hot, avec la liste des modalités fixée
NOMINAL = {
    "home_ownership": ["MORTGAGE", "OWN", "RENT"],
    "loan_purpose": [
        "DEBTCONSOLIDATION",
        "EDUCATION",
        "HOMEIMPROVEMENT",
        "MEDICAL",
        "PERSONAL",
        "VENTURE",
    ],
}
NOM_COLS = list(NOMINAL)

FEATURE_COLUMNS = NUM_COLS + ORD_COLS + NOM_COLS
LABELS = {0: "non_defaut", 1: "defaut"}


def load_data():
    """Lit le CSV, supprime les colonnes redondantes et les valeurs aberrantes (IQR)."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {DATA_PATH}\n"
            "Placez data.csv dans le dossier data/ du projet."
        )
    df = pd.read_csv(DATA_PATH).rename(columns=RENAME)
    df = df[list(RENAME.values())]  # ignore LTI Group, Income Group, Age Group, ...

    # Garde-fou : une modalité absente de nos listes serait ignorée / encodée -1 sans erreur
    for col, order in {**ORDINAL, **NOMINAL}.items():
        inconnues = set(df[col].unique()) - set(order)
        assert not inconnues, f"Modalités inattendues dans {col} : {inconnues}"

    # Suppression des outliers (IQR), comme dans le notebook
    for col in NUM_COLS:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        df = df[(df[col] >= q1 - 1.5 * iqr) & (df[col] <= q3 + 1.5 * iqr)]

    X = df[FEATURE_COLUMNS].copy()
    y = df["default_status"].astype(int)
    return X, y


def build_pipeline():
    preprocess = ColumnTransformer(
        [
            ("num", "passthrough", NUM_COLS),
            (
                "ord",
                OrdinalEncoder(categories=[ORDINAL[c] for c in ORD_COLS]),
                ORD_COLS,
            ),
            (
                "nom",
                OneHotEncoder(
                    categories=[NOMINAL[c] for c in NOM_COLS],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                NOM_COLS,
            ),
        ]
    )
    # Meilleurs hyperparamètres trouvés par GridSearchCV (notebook)
    clf = GradientBoostingClassifier(
        n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42
    )
    return Pipeline([("prep", preprocess), ("clf", clf)])


def report(name, y_true, y_pred, y_score):
    print(
        f"{name:<28} acc={accuracy_score(y_true, y_pred):.3f}  "
        f"prec={precision_score(y_true, y_pred, zero_division=0):.3f}  "
        f"rec={recall_score(y_true, y_pred):.3f}  "
        f"f1={f1_score(y_true, y_pred):.3f}  auc={roc_auc_score(y_true, y_score):.3f}"
    )


def main():
    X, y = load_data()
    print(f"{len(X)} emprunteurs, {y.mean():.1%} de défauts.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_pipeline()

    # Choix du seuil de décision SANS toucher au jeu de test :
    # probabilités "out-of-fold" sur le train, puis seuil qui maximise le F1.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    threshold = float(thr[int(np.argmax(f1s))])
    print(f"Seuil optimal (validation croisée) : {threshold:.3f}")

    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    report("Test, seuil 0.5", y_test, (proba >= 0.5).astype(int), proba)
    report(f"Test, seuil {threshold:.2f}", y_test, (proba >= threshold).astype(int), proba)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "threshold": threshold,
            "labels": LABELS,
            "feature_columns": FEATURE_COLUMNS,
        },
        MODEL_PATH,
    )
    print(f"Modèle sauvegardé dans {MODEL_PATH}")


if __name__ == "__main__":
    main()
