import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Risque de crédit")
st.title("Risque de défaut de crédit")
st.write("Saisissez la demande de prêt : l'API estime la probabilité de défaut.")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Âge", min_value=18, max_value=100, value=28, step=1)
    annual_income = st.number_input("Revenu annuel", min_value=1, value=55000, step=1000)
    employment_length = st.number_input("Ancienneté pro (années)", min_value=0.0, value=4.0, step=1.0)
    loan_amount = st.number_input("Montant du prêt", min_value=1, value=8000, step=500)
    interest_rate = st.number_input("Taux d'intérêt (%)", min_value=0.0, value=11.0, step=0.1)
with col2:
    credit_history_length = st.number_input("Historique de crédit (années)", min_value=0, value=4, step=1)
    loan_grade = st.selectbox("Grade du prêt", list("ABCDEFG"), index=1)
    previous_default = st.selectbox("Défaut antérieur", ["No", "Yes"])
    home_ownership = st.selectbox("Logement", ["MORTGAGE", "OWN", "RENT"], index=2)
    loan_purpose = st.selectbox(
        "Objet du prêt",
        ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"],
        index=1,
    )

if st.button("Prédire"):
    payload = {
        "age": age,
        "annual_income": annual_income,
        "employment_length": employment_length,
        "loan_amount": loan_amount,
        "interest_rate": interest_rate,
        "credit_history_length": credit_history_length,
        "loan_grade": loan_grade,
        "previous_default": previous_default,
        "home_ownership": home_ownership,
        "loan_purpose": loan_purpose,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
    except requests.exceptions.RequestException:
        st.error("Impossible de joindre l'API. Le serveur est-il lancé ?")
    else:
        if response.status_code == 200:
            result = response.json()
            msg = f"Résultat prédit : {result['class_name']} (P(défaut) = {result['default_probability']:.1%})"
            (st.error if result["class_id"] == 1 else st.success)(msg)
            st.bar_chart(pd.Series(result["probabilities"]))
        else:
            erreurs = response.json().get("detail", [])
            if response.status_code == 422 and isinstance(erreurs, list):
                for e in erreurs:
                    st.error(f"Champ « {e['loc'][-1]} » invalide : {e['msg']}")
            else:
                st.error(f"Erreur {response.status_code} : {erreurs}")
